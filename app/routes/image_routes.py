"""Image processing API routes.

Endpoints:
- POST   /api/jobs          create an inpainting job (image + mask)
- GET    /api/jobs/{id}     job status (session-scoped)
- GET    /api/jobs/{id}/result  result image (session-scoped)
- GET    /api/health        server health + queue info
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse

from app.config import settings
from app.services.session_service import SESSION_COOKIE_NAME, COOKIE_MAX_AGE_SECONDS
from app.services.image_validation import (
    validate_image,
    validate_mask,
    safe_filename,
    is_safe_path,
    ValidationError,
)

router = APIRouter()


def _services(request: Request):
    app = request.app
    return (
        app.state.session_service if hasattr(app.state, "session_service") else None,
        app.state.inpainting_service if hasattr(app.state, "inpainting_service") else None,
        app.state.job_queue if hasattr(app.state, "job_queue") else None,
    )


def _resolve_session(request: Request, session_service):
    """Return the session id resolved by the middleware (creating one if needed)."""
    if session_service is None:
        return None
    session_id = getattr(request.state, "session_id", None)
    if session_id is None:
        # Defensive fallback if middleware did not run.
        session_id = session_service.create_session_id()
        session_service.touch(session_id)
    return session_id


def _read_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks, enforcing the size cap before disk write."""
    chunks = []
    total = 0
    while True:
        chunk = upload.file.read(1024 * 1024)  # 1 MB chunks
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/api/jobs")
async def create_job(request: Request, image: UploadFile = File(...), mask: UploadFile = File(...)):
    session_service, _, job_queue = _services(request)
    if session_service is None or job_queue is None:
        raise HTTPException(status_code=503, detail="Server not ready.")

    session_id = _resolve_session(request, session_service)

    # Per-session active-job limit (server-side enforcement).
    if not session_service.can_start_job(session_id):
        return JSONResponse(
            status_code=409,
            content={"detail": "You already have an image being processed. Please wait for it to finish."},
        )

    # --- Read and validate image (size cap before disk) ---
    try:
        image_bytes = _read_bounded(image, settings.max_file_size_bytes)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"detail": "Failed to read image upload."})

    try:
        image_info = validate_image(image_bytes, image.filename or "image")
    except ValidationError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # --- Read and validate mask ---
    try:
        mask_bytes = _read_bounded(mask, settings.max_file_size_bytes)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"detail": "Failed to read mask upload."})

    try:
        validate_mask(mask_bytes, mask.filename or "mask", (image_info.width, image_info.height))
    except ValidationError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # --- Write to unique, safe temp filenames ---
    try:
        Path(settings.uploads_dir).mkdir(parents=True, exist_ok=True)
        Path(settings.masks_dir).mkdir(parents=True, exist_ok=True)

        image_name = safe_filename(image.filename or "image", "img_")
        mask_name = safe_filename(mask.filename or "mask", "mask_")

        image_path = str(Path(settings.uploads_dir) / image_name)
        mask_path = str(Path(settings.masks_dir) / mask_name)

        if not is_safe_path(settings.uploads_dir, image_path):
            raise HTTPException(status_code=400, detail="Invalid image filename.")
        if not is_safe_path(settings.masks_dir, mask_path):
            raise HTTPException(status_code=400, detail="Invalid mask filename.")

        with open(image_path, "wb") as f:
            f.write(image_bytes)
        with open(mask_path, "wb") as f:
            f.write(mask_bytes)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"detail": "Failed to save uploaded files."})

    # --- Submit to the bounded queue ---
    job, error = job_queue.submit(session_id, image_path, mask_path)
    if error is not None:
        for p in (image_path, mask_path):
            try:
                os.unlink(p)
            except OSError:
                pass
        status = 429 if "Too many people" in error else 409
        return JSONResponse(status_code=status, content={"detail": error})

    response = JSONResponse(
        status_code=201,
        content={
            "job_id": job.job_id,
            "status": job.status,
            "message": "Job created and queued.",
        },
    )
    signed = session_service.sign_session_id(session_id)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        signed,
        max_age=COOKIE_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
    )
    return response


@router.get("/api/jobs/{job_id}")
async def job_status(job_id: str, request: Request):
    session_service, _, job_queue = _services(request)
    if session_service is None or job_queue is None:
        raise HTTPException(status_code=503, detail="Server not ready.")

    session_id = _resolve_session(request, session_service)
    data = job_queue.get_status(job_id, session_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Job not found or not owned by this session.")
    return JSONResponse(content=data)


@router.get("/api/jobs/{job_id}/result")
async def job_result(job_id: str, request: Request):
    _, _, job_queue = _services(request)
    if job_queue is None:
        raise HTTPException(status_code=503, detail="Server not ready.")

    session_service = _services(request)[0]
    session_id = _resolve_session(request, session_service)
    result_path = job_queue.get_result_path(job_id, session_id)
    if not result_path:
        raise HTTPException(
            status_code=404,
            detail="Result not available, not ready, or not owned by this session.",
        )
    if not Path(result_path).exists():
        raise HTTPException(status_code=404, detail="Result file missing.")
    return FileResponse(result_path, media_type="image/png", filename="result.png")


@router.get("/api/health")
async def health(request: Request):
    _, inpainting_service, job_queue = _services(request)
    info = {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "lama_loaded": inpainting_service.is_loaded() if inpainting_service else False,
        "lama_device": settings.lama_device,
    }
    if job_queue is not None:
        info["queue"] = job_queue.stats()
    else:
        info["queue"] = None
    return JSONResponse(content=info)
