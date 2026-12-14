"""Application configuration loaded from environment variables."""

import os
from dotenv import load_dotenv

load_dotenv()


def _env(name, default):
    return os.getenv(name, default)


def _env_int(name, default):
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name, default=False):
    return os.getenv(name, str(default)).lower() in ("1", "true", "yes", "on")


def _env_list(name, default):
    raw = os.getenv(name, default)
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings:
    # Application
    app_name: str = _env("APP_NAME", "AI Object Remover")
    app_version: str = _env("APP_VERSION", "1.0.0")
    debug: bool = _env_bool("DEBUG", False)

    # Security
    secret_key: str = _env("SECRET_KEY", "change-me-to-a-long-random-secret-key")

    # Server
    host: str = _env("HOST", "0.0.0.0")
    port: int = _env_int("PORT", 8000)
    workers: int = _env_int("WORKERS", 1)

    # Storage
    storage_root: str = _env("STORAGE_ROOT", "storage")
    uploads_dir: str = _env("UPLOADS_DIR", "storage/uploads")
    masks_dir: str = _env("MASKS_DIR", "storage/masks")
    results_dir: str = _env("RESULTS_DIR", "storage/results")

    # Retention / cleanup
    retention_seconds: int = _env_int("RETENTION_SECONDS", 900)   # 15 minutes
    cleanup_interval_seconds: int = _env_int("CLEANUP_INTERVAL_SECONDS", 60)

    # Upload limits
    max_file_size_bytes: int = _env_int("MAX_FILE_SIZE_BYTES", 15728640)  # 15 MB
    max_image_pixels: int = _env_int("MAX_IMAGE_PIXELS", 16777216)        # ~16 MP
    min_image_dimension: int = _env_int("MIN_IMAGE_DIMENSION", 64)
    max_image_dimension: int = _env_int("MAX_IMAGE_DIMENSION", 4096)
    allowed_extensions: list = _env_list(
        "ALLOWED_EXTENSIONS", "jpg,jpeg,png,webp"
    )

    # LaMa model
    lama_model_path: str = _env("LAMA_MODEL_PATH", "") or "models/lama_fp32.onnx"
    lama_device: str = _env("LAMA_DEVICE", "cpu")
    # Development/tests only: use OpenCV inpainting when LaMa is missing.
    allow_opencv_fallback: bool = _env_bool("ALLOW_OPENCV_FALLBACK", False)
    # If set, intermediate pipeline images are saved here. These are user
    # images and are NOT auto-deleted: leave empty in production.
    debug_pipeline_dir: str = _env("DEBUG_PIPELINE_DIR", "")

    # Mask preprocessing (applied identically to LaMa and fallback paths)
    mask_dilation_px: int = _env_int("MASK_DILATION_PX", 2)
    mask_feather_px: int = _env_int("MASK_FEATHER_PX", 3)

    # OpenCV Navier-Stokes fallback inpaint radius (chosen by synthetic-scene
    # PSNR tests). 0 = auto (6).
    inpaint_radius: int = _env_int("INPAINT_RADIUS", 0)

    # Job queue / concurrency
    max_active_workers: int = _env_int("MAX_ACTIVE_WORKERS", 1)
    max_waiting_jobs: int = _env_int("MAX_WAITING_JOBS", 15)
    session_job_ttl_seconds: int = _env_int("SESSION_JOB_TTL_SECONDS", 1800)

    # AdSense placeholders
    adsense_publisher_id: str = _env("ADSENSE_PUBLISHER_ID", "ca-pub-XXXXXXXXXXXXXXXX")
    adsense_slot_hero: str = _env("ADSENSE_SLOT_HERO", "0000000000")
    adsense_slot_sections: str = _env("ADSENSE_SLOT_SECTIONS", "0000000000")
    adsense_slot_faq: str = _env("ADSENSE_SLOT_FAQ", "0000000000")
    adsense_slot_editor: str = _env("ADSENSE_SLOT_EDITOR", "0000000000")
    adsense_slot_result: str = _env("ADSENSE_SLOT_RESULT", "0000000000")

    @property
    def is_production(self) -> bool:
        return not self.debug

    @property
    def cookie_secure(self) -> bool:
        """Secure session cookie by default in production.

        Set COOKIE_SECURE=true/false in .env to override. For local HTTP
        development use DEBUG=true (or COOKIE_SECURE=false), otherwise the
        browser will not send the cookie back over plain http://localhost.
        """
        raw = os.getenv("COOKIE_SECURE")
        if raw is None:
            return self.is_production
        return raw.lower() in ("1", "true", "yes", "on")


settings = Settings()
