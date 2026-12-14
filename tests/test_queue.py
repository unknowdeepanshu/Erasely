"""Unit tests: session slot atomicity, queue isolation, cleanup."""

import os
import time
from pathlib import Path

from app.services.session_service import SessionService
from app.services.job_queue import JobQueue


def test_try_register_job_is_atomic():
    ss = SessionService(secret_key="k")
    assert ss.try_register_job("s1", "job-a") is True
    # Second claim while job-a is active must be rejected.
    assert ss.try_register_job("s1", "job-b") is False
    # Different session unaffected.
    assert ss.try_register_job("s2", "job-c") is True
    # After job-a ends, s1 may claim again.
    ss.job_ended("s1", "job-a")
    assert ss.try_register_job("s1", "job-b") is True


def test_multiple_sessions_isolated_results():
    ss = SessionService(secret_key="k")
    results = {}

    def process(job):
        job.result_path = f"/tmp/{job.session_id}.png"
        results[job.session_id] = job.job_id

    jq = JobQueue(session_service=ss, process_job=process, max_workers=1, max_waiting=10)
    try:
        j1, e1 = jq.submit("alice", "/tmp/a.png", "/tmp/am.png")
        j2, e2 = jq.submit("bob", "/tmp/b.png", "/tmp/bm.png")
        assert e1 is None and e2 is None
        # Wait for both to finish.
        for _ in range(100):
            s1 = jq.get_status(j1.job_id, "alice")
            s2 = jq.get_status(j2.job_id, "bob")
            if s1 and s2 and s1["status"] == "completed" and s2["status"] == "completed":
                break
            time.sleep(0.05)
        # Each session sees only its own job/result.
        assert jq.get_status(j1.job_id, "bob") is None
        assert jq.get_status(j2.job_id, "alice") is None
        assert jq.get_result_path(j1.job_id, "alice") == "/tmp/alice.png"
        assert jq.get_result_path(j1.job_id, "bob") is None
        assert jq.get_result_path(j2.job_id, "bob") == "/tmp/bob.png"
    finally:
        jq.stop()


def test_cleanup_deletes_expired_files(tmp_path, monkeypatch):
    import app.main as main_mod

    old = tmp_path / "old.png"
    old.write_bytes(b"x")
    fresh = tmp_path / "fresh.png"
    fresh.write_bytes(b"x")
    past = time.time() - 100000
    os.utime(old, (past, past))

    monkeypatch.setattr(main_mod.settings, "uploads_dir", str(tmp_path))
    monkeypatch.setattr(main_mod.settings, "masks_dir", str(tmp_path / "masks"))
    monkeypatch.setattr(main_mod.settings, "results_dir", str(tmp_path / "results"))
    monkeypatch.setattr(main_mod.settings, "retention_seconds", 900)

    main_mod._perform_cleanup()
    assert not old.exists()
    assert fresh.exists()
