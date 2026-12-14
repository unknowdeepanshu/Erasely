"""Run real LaMa on the red-car regression image and extra mask cases.

    python scripts/regression.py

Writes all intermediate images to regression_output/. LOOK at 07_final.png in
each folder: the numbers below cannot tell you whether the fill looks natural.
"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services.inpainting_service import InpaintingService  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
OUT = ROOT / "regression_output"


def main() -> None:
    svc = InpaintingService(allow_fallback=False, debug_dir=str(OUT))
    if not svc.is_loaded():
        sys.exit("LaMa is not loaded. Run: python scripts/download_lama.py")
    image = cv2.imread(str(FIX / "cars.jpg"))
    h, w = image.shape[:2]

    def box(x0, y0, x1, y1):
        m = np.zeros((h, w), np.uint8)
        m[y0:y1, x0:x1] = 255
        return m

    cases = {
        "red_car": cv2.imread(str(FIX / "car_mask.png"), cv2.IMREAD_GRAYSCALE),
        "small_cloud": box(170, 300, 235, 345),
        "large_area": box(250, 420, 750, 760),
        "complex_horizon_clouds": box(520, 320, 700, 420),
        "image_corner": box(w - 180, h - 150, w, h),
    }
    OUT.mkdir(exist_ok=True)
    for name, mask in cases.items():
        src, mp = OUT / f"{name}.jpg", OUT / f"{name}_mask.png"
        shutil.copy(FIX / "cars.jpg", src)
        cv2.imwrite(str(mp), mask)
        res = OUT / f"{name}_result.png"
        svc.inpaint(str(src), str(mp), str(res))
        out = cv2.imread(str(res))
        _, alpha = svc.preprocess_mask(mask)
        changed = int((out != image).any(axis=2)[alpha == 0].sum())
        print(f"{name}: size_ok={out.shape == image.shape} changed_outside_mask={changed}")


if __name__ == "__main__":
    main()
