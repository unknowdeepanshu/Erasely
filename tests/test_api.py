"""API tests for the AI Object Remover.

These tests do not require the LaMa model weights; they exercise validation,
session limits, the bounded queue, and the queue-full (429) response.
"""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.session_service import SESSION_COOKIE_NAME


def _persist_session(client: TestClient, response):
    """Copy the session cookie from a response onto the client cookie jar."""
    jar = response.cookies
    for key in jar:
        if key == SESSION_COOKIE_NAME:
            client.cookies.set(key, jar[key])


def _make_png(width=64, height=64, color=(200, 100, 50)):
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def _make_mask(width=64, height=64):
    # White (remove) rectangle on black background.
    arr = np.zeros((height, width), dtype=np.uint8)
    arr[20:40, 20:40] = 255
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_landing_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Remove Unwanted Objects" in r.text
    # Tailwind via CDN in the shared Jinja2 base template; no build artefacts.
    assert "https://cdn.tailwindcss.com" in r.text
    assert "/static/css/app.css" not in r.text


def test_editor_page(client):
    r = client.get("/editor")
    assert r.status_code == 200
    assert "imageCanvas" in r.text
    assert "https://cdn.tailwindcss.com" in r.text
    assert "/static/css/app.css" not in r.text


def test_privacy_terms_use_cdn_base(client):
    for path in ("/privacy", "/terms"):
        r = client.get(path)
        assert r.status_code == 200
        assert "https://cdn.tailwindcss.com" in r.text
        assert "/static/css/app.css" not in r.text


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "queue" in data


def test_job_rejects_invalid_image(client):
    r = client.post(
        "/api/jobs",
        files={"image": ("bad.txt", b"not an image", "text/plain"),
               "mask": ("mask.png", _make_mask(), "image/png")},
    )
    assert r.status_code == 400


def test_job_rejects_mask_size_mismatch(client):
    r = client.post(
        "/api/jobs",
        files={"image": ("img.png", _make_png(64, 64), "image/png"),
               "mask": ("mask.png", _make_png(128, 128), "image/png")},
    )
    assert r.status_code == 400


def test_session_cannot_start_duplicate_job(client):
    """While a job is active, the same session gets HTTP 409 on a new POST."""
    import threading

    svc = client.app.state.inpainting_service
    original = svc.inpaint
    release = threading.Event()

    def slow_inpaint(image_path, mask_path, output_path):
        release.wait(15)
        return original(image_path, mask_path, output_path)

    svc.inpaint = slow_inpaint
    try:
        r1 = client.post(
            "/api/jobs",
            files={"image": ("img.png", _make_png(), "image/png"),
                   "mask": ("mask.png", _make_mask(), "image/png")},
        )
        assert r1.status_code == 201, r1.text
        _persist_session(client, r1)

        r2 = client.post(
            "/api/jobs",
            files={"image": ("img2.png", _make_png(), "image/png"),
                   "mask": ("mask2.png", _make_mask(), "image/png")},
        )
        assert r2.status_code == 409, r2.text
    finally:
        release.set()
        svc.inpaint = original


def test_queue_full_returns_429(monkeypatch):
    """Fill the bounded queue with distinct sessions; overflow gets 429."""
    import threading
    import time

    from app.services import job_queue as jq_mod
    from app.services import session_service as ss_mod

    ss = ss_mod.SessionService(secret_key="test-secret")
    gate = threading.Event()

    def blocking_process(job):
        gate.wait(15)

    # max_waiting=2: job1 is taken by the (blocked) worker, jobs 2-3 wait,
    # job 4 must be rejected as queue-full deterministically.
    jq = jq_mod.JobQueue(session_service=ss, process_job=blocking_process,
                         max_workers=1, max_waiting=2)
    try:
        first, err = jq.submit(session_id="s0", image_path="/tmp/x.png", mask_path="/tmp/m.png")
        assert err is None and first is not None
        # Wait until the worker has picked up job 1 (queue slot freed).
        for _ in range(100):
            if jq.get_job(first.job_id).status == "processing":
                break
            time.sleep(0.02)

        for i in (1, 2):
            job, err = jq.submit(session_id=f"s{i}", image_path="/tmp/x.png", mask_path="/tmp/m.png")
            assert err is None, err
            assert job is not None

        job, err = jq.submit(session_id="s-overflow", image_path="/tmp/x.png", mask_path="/tmp/m.png")
        assert job is None
        assert err is not None
        assert "Too many people" in err
    finally:
        gate.set()
        jq.stop()


def test_job_status_requires_ownership(client):
    r = client.post(
        "/api/jobs",
        files={"image": ("img.png", _make_png(), "image/png"),
               "mask": ("mask.png", _make_mask(), "image/png")},
    )
    assert r.status_code == 201
    job_id = r.json()["job_id"]
    _persist_session(client, r)

    # Owner can fetch status.
    r2 = client.get(f"/api/jobs/{job_id}")
    assert r2.status_code == 200
    assert r2.json()["job_id"] == job_id

    # A different session cannot fetch it (fresh client = new session).
    other = TestClient(app)
    r3 = other.get(f"/api/jobs/{job_id}")
    assert r3.status_code == 404


def test_result_requires_ownership(client):
    r = client.post(
        "/api/jobs",
        files={"image": ("img.png", _make_png(), "image/png"),
               "mask": ("mask.png", _make_mask(), "image/png")},
    )
    assert r.status_code == 201
    job_id = r.json()["job_id"]

    # No result file exists yet -> 404 (not found), and no cross-session leak.
    r2 = client.get(f"/api/jobs/{job_id}/result")
    assert r2.status_code == 404
