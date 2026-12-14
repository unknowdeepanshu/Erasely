"""Bounded, in-memory job queue with a single LaMa inference worker.

Design:
- One background worker thread pulls jobs from a bounded queue.Queue.
- MAX_ACTIVE_WORKERS = 1 means exactly one image is being inpainted at a time.
- MAX_WAITING_JOBS caps how many jobs may wait. New submissions beyond that
  receive HTTP 429.
- Job statuses: queued -> processing -> completed | failed.
- All shared state is protected by a threading.Lock.
- No database: jobs live in memory and are lost on restart (handled gracefully).
"""

from __future__ import annotations

import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

from app.config import settings
from app.services.session_service import SessionService


JOB_STATUS_QUEUED = "queued"
JOB_STATUS_PROCESSING = "processing"
JOB_STATUS_COMPLETED = "completed"
JOB_STATUS_FAILED = "failed"

TERMINAL_STATUSES = {JOB_STATUS_COMPLETED, JOB_STATUS_FAILED}


@dataclass
class Job:
    job_id: str
    session_id: str
    status: str = JOB_STATUS_QUEUED
    message: str = ""
    image_path: str = ""
    mask_path: str = ""
    result_path: str = ""
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def to_dict(self, include_paths: bool = False) -> dict:
        data = {
            "job_id": self.job_id,
            "status": self.status,
            "message": self.message,
            "created_at": self.created_at,
        }
        if self.started_at is not None:
            data["started_at"] = self.started_at
        if self.finished_at is not None:
            data["finished_at"] = self.finished_at
        if self.error:
            data["error"] = self.error
        if include_paths:
            data["image_path"] = self.image_path
            data["mask_path"] = self.mask_path
            data["result_path"] = self.result_path
        return data


class JobQueue:
    """Bounded queue + single worker + thread-safe job store."""

    def __init__(
        self,
        session_service: SessionService,
        process_job: Callable[[Job], None],
        max_workers: int = 1,
        max_waiting: int = 15,
    ):
        if max_workers < 1:
            max_workers = 1
        self.session_service = session_service
        self.process_job = process_job
        self.max_workers = max_workers
        self.max_waiting = max_waiting

        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._queue: "queue.Queue[Job]" = queue.Queue(maxsize=max_waiting)

        self._worker_threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._start_workers()

    # ------------------------------------------------------------------ start
    def _start_workers(self) -> None:
        for _ in range(self.max_workers):
            t = threading.Thread(target=self._worker_loop, name=f"lama-worker-{_}", daemon=True)
            t.start()
            self._worker_threads.append(t)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job: Job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._run_job(job)
            finally:
                self._queue.task_done()

    def _run_job(self, job: Job) -> None:
        with self._lock:
            job.status = JOB_STATUS_PROCESSING
            job.started_at = time.time()
            job.message = "Removing object with LaMa..."
            self._jobs[job.job_id] = job

        try:
            self.process_job(job)
            with self._lock:
                if job.status == JOB_STATUS_PROCESSING:
                    job.status = JOB_STATUS_COMPLETED
                    job.message = "Processing complete."
                job.finished_at = time.time()
                self._jobs[job.job_id] = job
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = JOB_STATUS_FAILED
                job.error = str(exc)
                job.message = "Processing failed."
                job.finished_at = time.time()
                self._jobs[job.job_id] = job
        finally:
            # Release the session so the user can start a new image.
            self.session_service.job_ended(job.session_id, job.job_id)

    # ------------------------------------------------------------------ submit
    def submit(
        self,
        session_id: str,
        image_path: str,
        mask_path: str,
    ) -> tuple[Optional[Job], Optional[str]]:
        """Create and enqueue a job.

        Returns (job, None) on success, or (None, error_message) when the
        session already has an active job or the queue is full.
        """
        job = Job(
            job_id=str(uuid.uuid4()),
            session_id=session_id,
            image_path=image_path,
            mask_path=mask_path,
        )

        # Per-session active-job limit, enforced atomically (server-side).
        if not self.session_service.try_register_job(session_id, job.job_id):
            return None, "You already have an image being processed. Please wait for it to finish."

        with self._lock:
            self._jobs[job.job_id] = job

        try:
            # Non-blocking put: if the queue is full, reject with 429.
            self._queue.put(job, block=False)
        except queue.Full:
            # Queue full: undo the session registration and reject.
            self.session_service.job_ended(session_id, job.job_id)
            with self._lock:
                self._jobs.pop(job.job_id, None)
            return None, (
                "Too many people are using the tool right now. "
                "Please try again in a little while."
            )

        return job, None

    # ------------------------------------------------------------------ status / result
    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_status(self, job_id: str, session_id: str) -> Optional[dict]:
        """Return job status dict only if the session owns the job."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.session_id != session_id:
            return None  # never expose another session's job
        return job.to_dict()

    def get_result_path(self, job_id: str, session_id: str) -> Optional[str]:
        """Return the result path only if the session owns the job and it is done."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.session_id != session_id:
            return None
        if job.status != JOB_STATUS_COMPLETED or not job.result_path:
            return None
        return job.result_path

    def stats(self) -> dict:
        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j.status == JOB_STATUS_QUEUED)
            processing = sum(1 for j in self._jobs.values() if j.status == JOB_STATUS_PROCESSING)
            completed = sum(1 for j in self._jobs.values() if j.status == JOB_STATUS_COMPLETED)
            failed = sum(1 for j in self._jobs.values() if j.status == JOB_STATUS_FAILED)
            total = len(self._jobs)
        return {
            "max_active_workers": self.max_workers,
            "max_waiting_jobs": self.max_waiting,
            "waiting": self._queue.qsize(),
            "queued": queued,
            "processing": processing,
            "completed": completed,
            "failed": failed,
            "total_jobs": total,
        }

    def stop(self) -> None:
        self._stop.set()
        for t in self._worker_threads:
            t.join(timeout=2)

    def all_jobs(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())
