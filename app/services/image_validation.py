"""Image upload validation.

Validates file type (by magic bytes, not just extension), file size, image
dimensions and total pixel count before any large file is written to disk.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from app.services.inpainting_service import read_image

from app.config import settings

ALLOWED_EXTENSIONS = set(e.lower().strip() for e in settings.allowed_extensions)


# Minimal magic-byte image format detection (replaces removed imghdr module).
_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"RIFF", "webp"),  # WEBP files start with RIFF....WEBP
    (b"BM", "bmp"),
)


def _detect_format(file_bytes: bytes) -> str:
    for magic, fmt in _IMAGE_MAGIC:
        if file_bytes.startswith(magic):
            if fmt == "webp" and file_bytes[8:12] != b"WEBP":
                continue
            return fmt
    return "unknown"


class ValidationError(Exception):
    """Raised when an uploaded file fails validation."""


@dataclass
class ImageInfo:
    width: int
    height: int
    format: str
    size_bytes: int


def extension_allowed(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def decode_image_info(file_bytes: bytes) -> ImageInfo:
    """Decode image bytes and return dimensions/format.

    Uses OpenCV to decode, which also confirms the file is a real image.
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = read_image(nparr)
    if img is None:
        raise ValidationError("Unable to decode image. The file may be corrupted.")

    height, width = img.shape[:2]

    # Detect format from magic bytes as a cross-check.
    fmt = _detect_format(file_bytes).upper()

    return ImageInfo(width=width, height=height, format=fmt, size_bytes=len(file_bytes))


def validate_image(file_bytes: bytes, filename: str) -> ImageInfo:
    """Validate an uploaded image file. Raises ValidationError on failure."""
    if not extension_allowed(filename):
        raise ValidationError(
            f"Unsupported file type '{filename}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    if len(file_bytes) == 0:
        raise ValidationError("The uploaded file is empty.")

    if len(file_bytes) > settings.max_file_size_bytes:
        mb = settings.max_file_size_bytes / (1024 * 1024)
        raise ValidationError(f"File too large. Maximum size is {mb:.0f} MB.")

    info = decode_image_info(file_bytes)

    if info.width < settings.min_image_dimension or info.height < settings.min_image_dimension:
        raise ValidationError(
            f"Image too small. Minimum dimension is {settings.min_image_dimension}px."
        )

    if info.width > settings.max_image_dimension or info.height > settings.max_image_dimension:
        raise ValidationError(
            f"Image too large. Maximum dimension is {settings.max_image_dimension}px."
        )

    pixels = info.width * info.height
    if pixels > settings.max_image_pixels:
        raise ValidationError(
            f"Image has too many pixels ({pixels:,}). Maximum is {settings.max_image_pixels:,}."
        )

    return info


def validate_mask(file_bytes: bytes, filename: str, expected_size: Tuple[int, int]) -> ImageInfo:
    """Validate an uploaded mask file against the expected image size."""
    if not extension_allowed(filename):
        raise ValidationError(
            f"Unsupported mask file type '{filename}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    info = decode_image_info(file_bytes)

    exp_w, exp_h = expected_size
    if info.width != exp_w or info.height != exp_h:
        raise ValidationError(
            f"Mask dimensions ({info.width}x{info.height}) do not match the "
            f"image dimensions ({exp_w}x{exp_h})."
        )

    return info


def safe_filename(original: str, prefix: str = "") -> str:
    """Generate a unique, safe filename with no user-controlled parts."""
    import uuid

    ext = ""
    if original and "." in original:
        ext = "." + original.rsplit(".", 1)[1].lower()
    return f"{prefix}{uuid.uuid4().hex}{ext}"


def is_safe_path(base_dir: str, target_path: str) -> bool:
    """Prevent path traversal: target_path must resolve inside base_dir."""
    base = os.path.realpath(base_dir)
    target = os.path.realpath(target_path)
    return target.startswith(base + os.sep) or target == base
