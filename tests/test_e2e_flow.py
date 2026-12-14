"""End-to-end smoke test: full job flow through the real backend queue.

Uses FastAPI TestClient (lifespan starts the background worker). The inpainting
service falls back to OpenCV Telea (no LaMa weights needed), so this verifies
the complete pipeline: upload -> queue -> process -> result -> download.
"""

import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def _png(size=(256, 256)):
    # Vertical gradient background with a distinct red object in the centre.
    # (A solid-colour image legitimately inpaints to itself, so the masked
    # region would not change — a gradient scene is the honest test case.)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for y in range(size[1]):
        arr[y, :] = (int(200 * y / size[1]), 120, int(220 - 120 * y / size[1]))
    arr[90:160, 90:160] = (220, 30, 30)  # object to remove
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def _mask(size=(256, 256)):
    arr = np.zeros(size, dtype=np.uint8)
    arr[90:160, 90:160] = 255  # white = remove
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def test_full_remove_flow():
    with TestClient(app) as client:
        # 1. Health ok
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # 2. Create a job
        r = client.post(
            "/api/jobs",
            files={"image": ("img.png", _png(), "image/png"),
                   "mask": ("mask.png", _mask(), "image/png")},
        )
        assert r.status_code == 201, r.text
        body = r.json()
        job_id = body["job_id"]
        assert body["status"] == "queued"

        # Persist session cookie
        for key in r.cookies:
            client.cookies.set(key, r.cookies[key])

        # 3. Poll until completed
        status = None
        for _ in range(120):
            rr = client.get(f"/api/jobs/{job_id}")
            assert rr.status_code == 200
            status = rr.json()["status"]
            if status in ("completed", "failed"):
                break
            time.sleep(0.25)

        assert status == "completed", f"job did not complete: {status}"

        # 4. Fetch result
        rr = client.get(f"/api/jobs/{job_id}/result")
        assert rr.status_code == 200
        assert rr.headers["content-type"] == "image/png"
        data = rr.content
        assert len(data) > 100

        # 5. Result differs from the original in the masked area (real processing)
        orig = Image.open(io.BytesIO(_png())).convert("RGB")
        result = Image.open(io.BytesIO(data)).convert("RGB")
        assert result.size == orig.size
        a = np.asarray(orig).astype(int)
        b = np.asarray(result).astype(int)
        diff = np.abs(a - b)
        # Center masked region should have changed
        assert diff[90:160, 90:160].sum() > 0, "masked region was not modified"

        # 6. After completion, a new job can start (session released)
        r2 = client.post(
            "/api/jobs",
            files={"image": ("img2.png", _png(), "image/png"),
                   "mask": ("mask2.png", _mask(), "image/png")},
        )
        assert r2.status_code == 201, r2.text
