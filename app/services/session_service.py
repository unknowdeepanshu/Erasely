"""Lightweight, database-free session handling.

Sessions are identified by a randomly generated session id stored in a
signed, HttpOnly cookie. The server keeps, in memory, the id of the single
active job owned by each session. No user accounts and no persistent storage
are involved.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from itsdangerous import TimestampSigner, BadSignature, SignatureExpired

from app.config import settings


SESSION_COOKIE_NAME = "aor_session"
COOKIE_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days


@dataclass
class SessionData:
    session_id: str
    created_at: float = field(default_factory=time.time)
    active_job_id: Optional[str] = None
    active_job_terminal: bool = True  # True when no job is queued/processing


class SessionService:
    """Tracks one active job per session, in memory, thread-safe."""

    def __init__(self, secret_key: str):
        self._signer = TimestampSigner(secret_key)
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionData] = {}

    # ------------------------------------------------------------------ cookie
    def create_session_id(self) -> str:
        return secrets.token_urlsafe(32)

    def sign_session_id(self, session_id: str) -> str:
        return self._signer.sign(session_id.encode()).decode()

    def unsign_session_id(self, signed: str, max_age: int | None = None) -> Optional[str]:
        try:
            return self._signer.unsign(signed.encode(), max_age=max_age).decode()
        except (BadSignature, SignatureExpired, Exception):
            return None

    # ---------------------------------------------------------------- job limit
    def can_start_job(self, session_id: str) -> bool:
        """Return True if the session may start a new job.

        A session may start a new job only when it has no active job, or when
        its current job has reached a terminal state (completed/failed).
        """
        with self._lock:
            data = self._sessions.get(session_id)
            if data is None:
                return True
            return data.active_job_terminal

    def register_job(self, session_id: str, job_id: str) -> None:
        with self._lock:
            data = self._sessions.get(session_id)
            if data is None:
                data = SessionData(session_id=session_id)
                self._sessions[session_id] = data
            data.active_job_id = job_id
            data.active_job_terminal = False

    def try_register_job(self, session_id: str, job_id: str) -> bool:
        """Atomically claim the session's single active-job slot.

        Returns False (claim rejected) if the session already has a
        non-terminal job. This closes the check-then-act race between two
        simultaneous requests from the same session.
        """
        with self._lock:
            data = self._sessions.get(session_id)
            if data is not None and not data.active_job_terminal:
                return False
            if data is None:
                data = SessionData(session_id=session_id)
                self._sessions[session_id] = data
            data.active_job_id = job_id
            data.active_job_terminal = False
            return True

    def job_ended(self, session_id: str, job_id: str) -> None:
        """Mark the session's current job as terminal so a new one can start."""
        with self._lock:
            data = self._sessions.get(session_id)
            if data is None or data.active_job_id != job_id:
                return
            data.active_job_terminal = True

    def active_job_id_for(self, session_id: str) -> Optional[str]:
        with self._lock:
            data = self._sessions.get(session_id)
            return data.active_job_id if data else None

    def is_job_owner(self, session_id: str, job_id: str) -> bool:
        with self._lock:
            data = self._sessions.get(session_id)
            return data is not None and data.active_job_id == job_id

    def touch(self, session_id: str) -> None:
        with self._lock:
            data = self._sessions.get(session_id)
            if data is None:
                data = SessionData(session_id=session_id)
                self._sessions[session_id] = data
            data.created_at = time.time()

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)
