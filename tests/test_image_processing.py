"""Unit tests: inpainting actually changes the masked area and only it."""

import io

import numpy as np
import pytest
from PIL import Image

from app.services.inpainting_service import InpaintingService
from app.services.image_validation import validate_image, validate_mask, ValidationError


def _gradient_with_object(size=(256, 256)):
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for y in range(size[1]):
        arr[y, :] = (int(200 * y / size[1]), 120, int(220 - 120 * y / size[1]))
    arr[90:160, 90:160] = (220, 30, 30)
    return Image.fromarray(arr, mode="RGB")


def _mask(size=(256, 256)):
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[90:160, 90:160] = 255
    return Image.fromarray(arr, mode="L")


def test_inpaint_removes_object_preserves_rest(tmp_path):
    img_p = tmp_path / "img.png"
    mask_p = tmp_path / "mask.png"
    out_p = tmp_path / "out.png"
    _gradient_with_object().save(img_p)
    _mask().save(mask_p)

    svc = InpaintingService()
    svc.inpaint(str(img_p), str(mask_p), str(out_p))

    orig = np.asarray(_gradient_with_object()).astype(int)
    result = np.asarray(Image.open(out_p).convert("RGB")).astype(int)
    assert result.shape == orig.shape  # original dimensions restored

    diff = np.abs(result - orig)
    # Masked object region changed substantially...
    assert diff[90:160, 90:160].sum() > 0
    # ...everything beyond the dilation+feather band is preserved EXACTLY
    # (one-sided feather: alpha is 0 there, so original pixels pass through).
    margin = 20
    outside = diff.copy()
    outside[max(0, 90 - margin):160 + margin, max(0, 90 - margin):160 + margin] = 0
    assert outside.sum() == 0


def test_inpaint_rejects_size_mismatch(tmp_path):
    img_p = tmp_path / "img.png"
    _gradient_with_object().save(img_p)
    # Bad mask: different size written to disk -> service load resizes, but
    # validation layer must reject it before processing.
    buf = io.BytesIO()
    _mask((128, 128)).save(buf, format="PNG")
    img_buf = io.BytesIO()
    _gradient_with_object().save(img_buf, format="PNG")
    with pytest.raises(ValidationError):
        validate_mask(buf.getvalue(), "mask.png", (256, 256))


def test_validate_image_rejects_fake_png():
    with pytest.raises(ValidationError):
        validate_image(b"\x89PNG\r\n\x1a\n not really a png", "fake.png")


def test_validate_image_accepts_real_png():
    buf = io.BytesIO()
    _gradient_with_object().save(buf, format="PNG")
    info = validate_image(buf.getvalue(), "img.png")
    assert (info.width, info.height) == (256, 256)
    assert info.format == "PNG"
