"""AI Object Remover - FastAPI application."""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.services.session_service import SessionService, SESSION_COOKIE_NAME, COOKIE_MAX_AGE_SECONDS
from app.services.job_queue import JobQueue, JOB_STATUS_COMPLETED, JOB_STATUS_FAILED
from app.services.inpainting_service import InpaintingService
from app.routes import image_routes

# --------------------------------------------------------------------------- #
# Global services (created once at startup)
# --------------------------------------------------------------------------- #
session_service: SessionService | None = None
inpainting_service: InpaintingService | None = None
job_queue: JobQueue | None = None

_cleanup_thread: threading.Thread | None = None
_cleanup_stop = threading.Event()


def _ensure_storage_dirs() -> None:
    for d in (settings.uploads_dir, settings.masks_dir, settings.results_dir):
        Path(d).mkdir(parents=True, exist_ok=True)


def _cleanup_loop() -> None:
    """Background thread: delete temp files and stale jobs after retention."""
    while not _cleanup_stop.is_set():
        _cleanup_stop.wait(settings.cleanup_interval_seconds)
        if _cleanup_stop.is_set():
            break
        try:
            _perform_cleanup()
        except Exception as exc:  # noqa: BLE001
            print(f"[cleanup] error: {exc}")


def _perform_cleanup() -> None:
    now = time.time()
    retention = settings.retention_seconds
    folders = [settings.uploads_dir, settings.masks_dir, settings.results_dir]
    for folder in folders:
        p = Path(folder)
        if not p.exists():
            continue
        for file in p.iterdir():
            if file.name == ".gitkeep":
                continue
            if file.is_file() and (now - file.stat().st_mtime) > retention:
                try:
                    file.unlink()
                except OSError:
                    pass

    if job_queue is not None:
        for job in job_queue.all_jobs():
            if job.status in {JOB_STATUS_COMPLETED, JOB_STATUS_FAILED}:
                if job.finished_at and (now - job.finished_at) > retention:
                    with job_queue._lock:
                        job_queue._jobs.pop(job.job_id, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global session_service, inpainting_service, job_queue, _cleanup_thread

    _ensure_storage_dirs()

    session_service = SessionService(secret_key=settings.secret_key)
    inpainting_service = InpaintingService(
        model_path=settings.lama_model_path,
        device=settings.lama_device,
    )

    def process_job(job):
        assert inpainting_service is not None
        out_name = f"result_{Path(job.image_path).stem}.png"
        out_path = str(Path(settings.results_dir) / out_name)
        inpainting_service.inpaint(job.image_path, job.mask_path, out_path)
        job.result_path = out_path

    job_queue = JobQueue(
        session_service=session_service,
        process_job=process_job,
        max_workers=settings.max_active_workers,
        max_waiting=settings.max_waiting_jobs,
    )

    # Expose services to routes via app.state.
    app.state.session_service = session_service
    app.state.inpainting_service = inpainting_service
    app.state.job_queue = job_queue

    _cleanup_thread = threading.Thread(target=_cleanup_loop, name="cleanup", daemon=True)
    _cleanup_thread.start()

    print(f"[ai-object-remover] started (LaMa loaded={inpainting_service.is_loaded()})")
    yield

    _cleanup_stop.set()
    if job_queue is not None:
        job_queue.stop()
    if _cleanup_thread is not None:
        _cleanup_thread.join(timeout=3)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

# Static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Jinja2 templates (shared base.html loads Tailwind via CDN).
templates = Jinja2Templates(directory="app/templates")


# --------------------------------------------------------------------------- #
# Session middleware: every visitor gets a session id cookie
# --------------------------------------------------------------------------- #
@app.middleware("http")
async def session_middleware(request: Request, call_next):
    _ensure_storage_dirs()

    signed = request.cookies.get(SESSION_COOKIE_NAME)
    session_id = None
    created = False
    if signed and session_service is not None:
        session_id = session_service.unsign_session_id(signed)
    if session_id is None and session_service is not None:
        session_id = session_service.create_session_id()
        signed = session_service.sign_session_id(session_id)
        session_service.touch(session_id)
        created = True

    # Expose the resolved session to route handlers.
    request.state.session_id = session_id
    request.state.signed_session_id = signed

    response = await call_next(request)

    # Set the cookie when we created a session or the client sent none.
    if created or SESSION_COOKIE_NAME not in request.cookies:
        response.set_cookie(
            SESSION_COOKIE_NAME,
            signed,
            max_age=COOKIE_MAX_AGE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=settings.cookie_secure,
        )
    return response


# --------------------------------------------------------------------------- #
# Pages (rendered through the shared Jinja2 base template)
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
async def landing(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/editor", response_class=HTMLResponse)
async def editor(request: Request):
    return templates.TemplateResponse(request=request, name="editor.html")


_PRIVACY_BODY = (
    "<p>We do not create user accounts and we do not store your images "
    "permanently.</p>"
    "<p>When you upload an image, it is kept in a temporary folder with a "
    "unique, server-generated filename. It is processed by the AI "
    "object-removal model and then deleted automatically after a short "
    "retention period (15 minutes). Masks and processed results are deleted "
    "on the same schedule.</p>"
    "<p>We never share your images with third parties, and we do not build an "
    "image history or gallery tied to you. Because there are no accounts, we "
    "cannot link an uploaded image to a specific person.</p>"
    "<p>If you have questions, see the Contact link in the footer.</p>"
)

_TERMS_BODY = (
    "<p>The AI Object Remover is a free, ad-supported tool. You may upload one "
    "image at a time to remove unwanted objects using the LaMa inpainting "
    "model.</p>"
    "<p>You agree not to upload content you do not have rights to, and not to "
    "use the tool for unlawful purposes. Images are processed temporarily and "
    "deleted automatically; we do not guarantee that a processed result will "
    "remain available indefinitely.</p>"
    "<p>The service is provided &ldquo;as is&rdquo; without warranty. Because "
    "processing happens on a shared queue with a single AI worker, results may "
    "take a short while during busy periods.</p>"
)


def _privacy_terms_page(request: Request, title: str, body: str):
    return templates.TemplateResponse(
        request=request,
        name="simple.html",
        context={"title": title, "body": body, "app_name": settings.app_name},
    )


@app.get("/privacy", response_class=HTMLResponse)
async def privacy(request: Request):
    return _privacy_terms_page(request, "Privacy Policy", _PRIVACY_BODY)


@app.get("/terms", response_class=HTMLResponse)
async def terms(request: Request):
    return _privacy_terms_page(request, "Terms of Service", _TERMS_BODY)


# --------------------------------------------------------------------------- #
# API routes
# --------------------------------------------------------------------------- #
app.include_router(image_routes.router)
