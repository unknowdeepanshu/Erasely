"""LaMa image inpainting service (big-lama, ONNX Runtime).

The big-lama ONNX export is loaded once at startup. If it cannot be loaded,
jobs FAIL with a clear error. OpenCV Navier-Stokes inpainting is available only
when ALLOW_OPENCV_FALLBACK=true (development/tests): it drags edge colours
across large holes and produces vertical smearing, so it must never silently
stand in for LaMa.

Pipeline:
  soft mask -> threshold -> dilate -> square crop around the mask with context
  -> resize to 512x512 -> LaMa -> resize back -> composite into the original.

Mask convention: white (255) = remove & reconstruct, black (0) = preserve.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

from app.config import settings

logger = logging.getLogger("aor.inpainting")

LAMA_SIZE = 512  # the ONNX export has a fixed 512x512 input
MODEL_UNAVAILABLE = "Object removal is temporarily unavailable (LaMa model not loaded)."


def read_image(data: np.ndarray) -> np.ndarray | None:
    """Decode bytes the way the browser displays them.

    IMREAD_UNCHANGED ignores EXIF orientation, which the browser applies, so
    rotated phone JPEGs would not line up with their masks.
    """
    is_jpeg = data[:2].tobytes() == b"\xff\xd8"
    return cv2.imdecode(data, cv2.IMREAD_COLOR if is_jpeg else cv2.IMREAD_UNCHANGED)

# Mask convention: white (255) = remove & reconstruct, black (0) = preserve.


class InpaintingService:
    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cpu",
        mask_dilation_px: int | None = None,
        mask_feather_px: int | None = None,
        inpaint_radius: int | None = None,
        allow_fallback: bool | None = None,
        debug_dir: str | None = None,
    ):
        self.device = device
        self.allow_fallback = (
            settings.allow_opencv_fallback if allow_fallback is None else allow_fallback
        )
        self.debug_dir = settings.debug_pipeline_dir if debug_dir is None else debug_dir
        self.mask_dilation_px = (
            settings.mask_dilation_px if mask_dilation_px is None else mask_dilation_px
        )
        self.mask_feather_px = (
            settings.mask_feather_px if mask_feather_px is None else mask_feather_px
        )
        # 0 means auto (6, chosen by synthetic-scene PSNR tests).
        self.inpaint_radius = settings.inpaint_radius if inpaint_radius is None else inpaint_radius
        self.model_path = model_path or settings.lama_model_path
        self.model = None
        self.use_lama = False
        self._load_model()

    # ------------------------------------------------------------------ model
    def _load_model(self) -> None:
        """Load the LaMa ONNX model once."""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"{self.model_path} not found (run: python scripts/download_lama.py)"
                )
            import onnxruntime as ort  # type: ignore

            providers = ["CPUExecutionProvider"]
            if self.device == "cuda":
                providers.insert(0, "CUDAExecutionProvider")
            session = ort.InferenceSession(self.model_path, providers=providers)
            names = {i.name for i in session.get_inputs()}
            if names != {"image", "mask"}:
                raise ValueError(f"unexpected model inputs: {names}")
            self.model = session
            self.use_lama = True
            logger.info("LaMa model loaded from %s", self.model_path)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "LaMa NOT loaded: %s. %s",
                exc,
                "Using OpenCV fallback (low quality)."
                if self.allow_fallback
                else "Removal jobs will fail until this is fixed.",
            )

    def is_loaded(self) -> bool:
        return self.model is not None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _load_image(path: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Load an image as (BGR uint8 (H,W,3), alpha uint8 (H,W) or None)."""
        img = read_image(np.fromfile(path, np.uint8))
        if img is None:
            raise ValueError(f"Unable to read image: {path}")
        alpha = None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            alpha = img[:, :, 3].copy()
            img = img[:, :, :3]
        return img, alpha

    @staticmethod
    def _load_mask(path: str, size) -> np.ndarray:
        """Load mask as grayscale. Soft (anti-aliased) values are preserved;
        binarization happens in preprocess_mask(). The frontend always sends
        exact image dimensions; resizing here is a safety net only."""
        h, w = size
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Unable to read mask: {path}")
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        return mask

    @staticmethod
    def _validate_size(image: np.ndarray, mask: np.ndarray) -> None:
        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"Image and mask dimensions mismatch: image {image.shape[:2]}, "
                f"mask {mask.shape[:2]}."
            )

    # ------------------------------------------------------ connected-components analysis
    def _find_and_group_regions(self, hard_mask: np.ndarray) -> tuple[list[dict], np.ndarray]:
        """Find connected components in the hard mask and group nearby ones.

        Uses connected-component analysis with Union-Find grouping based on
        centroid distance. Returns a tuple of:
          - list of groups, each containing:
              - 'indices': list of component indices in this group
              - 'bbox':   combined (x, y, w, h) bounding box of the group
              - 'centroid': combined (cx, cy) centroid of the group
          - the labels array from connected-components analysis (for mask building)

        Small noise components (area <= 1) are filtered out.
        """
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            hard_mask, connectivity=8
        )

        # Collect significant regions (filter out noise)
        regions = []
        for label in range(1, n_labels):
            x, y, w, h, area = stats[label]
            if area <= 1:          # ignore single-pixel noise
                continue
            regions.append({
                'label': label,
                'bbox': (x, y, w, h),
                'centroid': (float(centroids[label][0]), float(centroids[label][1])),
                'area': area,
            })

        if not regions:
            return [], labels

        # Union-Find for grouping nearby regions
        n = len(regions)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            pi, pj = find(i), find(j)
            if pi != pj:
                parent[pi] = pj

        # Distance threshold: components within this many pixels are grouped
        # Base threshold on mask diagonal for scale-invariance
        import math
        mask_diag = math.hypot(hard_mask.shape[1], hard_mask.shape[0])
        threshold = max(24, int(mask_diag / 10))  # at least 24px, ~1/10 diagonal

        for i in range(n):
            for j in range(i + 1, n):
                cx1, cy1 = regions[i]['centroid']
                cx2, cy2 = regions[j]['centroid']
                dist = math.hypot(cx1 - cx2, cy1 - cy2)
                if dist < threshold:
                    union(i, j)

        # Build groups keyed by root parent
        groups: dict[int, list[int]] = {}
        for i in range(n):
            root = find(i)
            if root not in groups:
                groups[root] = []
            groups[root].append(i)

        # Compute combined bbox and centroid for each group
        result = []
        for root, indices in groups.items():
            all_x = min(regions[idx]['bbox'][0] for idx in indices)
            all_y = min(regions[idx]['bbox'][1] for idx in indices)
            all_w = max(regions[idx]['bbox'][0] + regions[idx]['bbox'][2] for idx in indices) - all_x
            all_h = max(regions[idx]['bbox'][1] + regions[idx]['bbox'][3] for idx in indices) - all_y

            cx = sum(regions[idx]['centroid'][0] for idx in indices) / len(indices)
            cy = sum(regions[idx]['centroid'][1] for idx in indices) / len(indices)

            result.append({
                'indices': indices,
                'bbox': (all_x, all_y, max(all_w, 1), max(all_h, 1)),
                'centroid': (cx, cy),
            })

        return result, labels

    # -------------------------------------------------------- mask preprocessing
    def preprocess_mask(self, mask_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (hard_mask uint8 {0,255}, feather_alpha float32 HxW).

        hard_mask is the thresholded, dilated mask fed to the inpainter.
        feather_alpha is 1.0 inside hard_mask, ramps down outside it over
        roughly mask_feather_px pixels, and is 0.0 beyond that band. Raises
        ValueError for an empty mask (e.g. everything erased) instead of
        silently returning the original image.
        """
        _, binary = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
        if not np.any(binary):
            raise ValueError(
                "Selection is empty. Paint over the object you want to remove first."
            )

        hard = binary
        d = max(0, int(self.mask_dilation_px))
        if d > 0:
            k = 2 * d + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            hard = cv2.dilate(binary, kernel, iterations=1)

        feather = max(0, int(self.mask_feather_px))
        if feather > 0:
            alpha = cv2.GaussianBlur(
                (hard > 0).astype(np.float32), (0, 0), sigmaX=float(feather)
            )
            alpha[hard > 0] = 1.0  # one-sided: ramp only outside the mask
            alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
        else:
            alpha = (hard > 0).astype(np.float32)
        return hard, alpha

    # ---------------------------------------------------------------- backends
    def _effective_radius(self) -> int:
        return int(self.inpaint_radius) if self.inpaint_radius and self.inpaint_radius > 0 else 6

    def _inpaint_opencv(self, image: np.ndarray, hard_mask: np.ndarray) -> np.ndarray:
        """OpenCV Navier-Stokes inpainting at full resolution."""
        result = cv2.inpaint(
            image,
            (hard_mask > 0).astype(np.uint8),
            inpaintRadius=self._effective_radius(),
            flags=cv2.INPAINT_NS,
        )
        return result

    def _prepare_lama_inputs(
        self, image_bgr: np.ndarray, hard_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int, int]]:
        """Crop around the mask and fit it to the model's 512x512 input.

        The crop keeps context on every side of the hole. It is reflect-padded
        to a square (never stretched); the mask is padded the same way so a
        reflected copy of the object is also hidden from the model.
        Returns (rgb uint8, mask uint8 {0,255}, (x0, y0, crop_w, crop_h, side)).

        This method is kept for backward compatibility; for multi-region masks
        callers should use _prepare_crop_for_region() instead.
        """
        # Use the full-mask bounding box (existing behavior)
        h, w = hard_mask.shape
        ys, xs = np.nonzero(hard_mask)
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        longest = max(bx1 - bx0, by1 - by0)
        want = max(LAMA_SIZE, longest + 2 * max(96, int(round(0.35 * longest))))
        cw, ch = min(want, w), min(want, h)
        x0 = min(max((bx0 + bx1 - cw) // 2, 0), w - cw)
        y0 = min(max((by0 + by1 - ch) // 2, 0), h - ch)
        side = max(cw, ch)

        def square(a):
            return cv2.copyMakeBorder(
                a[y0 : y0 + ch, x0 : x0 + cw], 0, side - ch, 0, side - cw,
                cv2.BORDER_REFLECT_101,
            )

        interp = cv2.INTER_AREA if side > LAMA_SIZE else cv2.INTER_CUBIC
        rgb = cv2.cvtColor(square(image_bgr), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (LAMA_SIZE, LAMA_SIZE), interpolation=interp)
        m = cv2.resize(
            square(hard_mask), (LAMA_SIZE, LAMA_SIZE),
            interpolation=cv2.INTER_AREA if side > LAMA_SIZE else cv2.INTER_LINEAR,
        )
        m = np.where(m > 0, 255, 0).astype(np.uint8)  # partial coverage = hole
        return rgb, m, (x0, y0, cw, ch, side)

    def _prepare_crop_for_region(
        self, image_bgr: np.ndarray, hard_mask: np.ndarray,
        x: int, y: int, w: int, h: int
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int, int]]:
        """Prepare LaMa inputs for a single rectangular region with context.

        Same crop logic as _prepare_lama_inputs but operates on the given
        (x, y, w, h) bounding box from a mask region. Returns
        (rgb uint8, mask uint8 {0,255}, (x0, y0, crop_w, crop_h, side)).
        """
        h_m, w_m = hard_mask.shape
        # Clamp bbox to mask bounds
        x = max(0, min(x, w_m - 1))
        y = max(0, min(y, h_m - 1))
        w = max(1, min(w, w_m - x))
        h = max(1, min(h, h_m - y))

        bx0 = x
        bx1 = min(x + w, w_m)
        by0 = y
        by1 = min(y + h, h_m)
        actual_w = bx1 - bx0
        actual_h = by1 - by0

        longest = max(actual_w, actual_h)
        want = max(LAMA_SIZE, longest + 2 * max(96, int(round(0.35 * longest))))
        cw, ch = min(want, w_m), min(want, h_m)
        x0 = min(max((bx0 + bx1 - cw) // 2, 0), w_m - cw)
        y0 = min(max((by0 + by1 - ch) // 2, 0), h_m - ch)
        side = max(cw, ch)

        def square(a):
            return cv2.copyMakeBorder(
                a[y0 : y0 + ch, x0 : x0 + cw], 0, side - ch, 0, side - cw,
                cv2.BORDER_REFLECT_101,
            )

        interp = cv2.INTER_AREA if side > LAMA_SIZE else cv2.INTER_CUBIC
        rgb = cv2.cvtColor(square(image_bgr), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (LAMA_SIZE, LAMA_SIZE), interpolation=interp)
        m = cv2.resize(
            square(hard_mask), (LAMA_SIZE, LAMA_SIZE),
            interpolation=cv2.INTER_AREA if side > LAMA_SIZE else cv2.INTER_LINEAR,
        )
        m = np.where(m > 0, 255, 0).astype(np.uint8)  # partial coverage = hole
        return rgb, m, (x0, y0, cw, ch, side)

    def _inpaint_lama(
        self, image: np.ndarray, hard_mask: np.ndarray, debug: dict | None = None
    ) -> np.ndarray:
        """Run LaMa and return a BGR uint8 image at the original size.

        If the hard_mask contains a single connected region, the crop is
        computed as before (backward compatible). If it contains multiple
        disconnected regions, they are processed independently and the
        results are composited back into the original image dimensions.
        """
        groups, labels = self._find_and_group_regions(hard_mask)

        if not groups:
            # No regions to process - return a copy of the original
            return image.copy()

        if len(groups) == 1:
            # Single region: use the existing single-crop path for backward compat
            rgb, mask_bin, (x0, y0, cw, ch, side) = self._prepare_lama_inputs(
                image, hard_mask
            )

            # Model contract: image RGB 0..1, mask {0,1}; output RGB 0..255.
            image_t = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            mask_t = (mask_bin > 0).astype(np.float32)[None, None]
            out = self.model.run(None, {"image": image_t, "mask": mask_t})[0]

            out = np.clip(out[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            if debug is not None:
                debug["04_model_input"] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                debug["05_model_mask"] = mask_bin
                debug["06_raw_model_output"] = out

            interp = cv2.INTER_CUBIC if side > LAMA_SIZE else cv2.INTER_AREA
            out = cv2.resize(out, (side, side), interpolation=interp)[:ch, :cw]
            result = image.copy()
            result[y0 : y0 + ch, x0 : x0 + cw] = out
            return result

        # Multiple regions: process each group independently
        return self._inpaint_lama_multi(image, hard_mask, groups, labels, debug)

    def _hard_mask_for_group(self, hard_mask: np.ndarray, labels: np.ndarray, group: dict) -> np.ndarray:
        """Create a temporary hard_mask containing only the specified group's regions.

        Builds a binary mask where only the pixels belonging to the group's
        components are white (255), all other pixels are black (0).
        """
        temp_mask = np.zeros_like(hard_mask)
        for idx in group['indices']:
            # idx is a 1-based component label from connectedComponentsWithStats
            temp_mask = np.where(labels == idx, 255, temp_mask)
        return temp_mask

    def _inpaint_lama_multi(
        self, image: np.ndarray, hard_mask: np.ndarray,
        groups: list[dict], labels: np.ndarray, debug: dict | None = None
    ) -> np.ndarray:
        """Run LaMa inpainting for multiple disconnected mask regions.

        Each group is processed independently (crop -> LaMa -> resize -> composite),
        then all results are merged into the original image dimensions.
        """
        result = image.copy()

        for gi, group in enumerate(groups):
            # Build a temporary hard_mask with only this group's components
            group_hard_mask = self._hard_mask_for_group(hard_mask, labels, group)

            # Prepare LaMa inputs using only this group's mask
            rgb, mask_bin, (x0, y0, cw, ch, side) = self._prepare_lama_inputs(
                image, group_hard_mask
            )

            # Model contract: image RGB 0..1, mask {0,1}; output RGB 0..255.
            image_t = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            mask_t = (mask_bin > 0).astype(np.float32)[None, None]
            out = self.model.run(None, {"image": image_t, "mask": mask_t})[0]

            out = np.clip(out[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            if debug is not None:
                debug[f"04_group_{gi}_input"] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                debug[f"05_group_{gi}_mask"] = mask_bin
                debug[f"06_group_{gi}_raw_output"] = out

            interp = cv2.INTER_CUBIC if side > LAMA_SIZE else cv2.INTER_AREA
            out = cv2.resize(out, (side, side), interpolation=interp)[:ch, :cw]

            # Composite this group's result into the result image at the correct position
            result[y0 : y0 + ch, x0 : x0 + cw] = out

        return result

    # ------------------------------------------------------------------ public
    def inpaint(self, image_path: str, mask_path: str, output_path: str) -> str:
        """Run inpainting and write the reconstructed image to output_path.

        Raises on failure (including an empty selection). Unmasked pixels
        outside the feather band are preserved exactly; output dimensions
        always equal the original image dimensions.
        """
        image, alpha_channel = self._load_image(image_path)
        mask_gray = self._load_mask(path=mask_path, size=image.shape[:2])
        self._validate_size(image, mask_gray)

        orig_h, orig_w = image.shape[:2]
        hard_mask, blend_alpha = self.preprocess_mask(mask_gray)

        debug = {} if self.debug_dir else None
        if self.use_lama and self.model is not None:
            result = self._inpaint_lama(image, hard_mask, debug)
        elif self.allow_fallback:
            result = self._inpaint_opencv(image, hard_mask)
        else:
            raise RuntimeError(MODEL_UNAVAILABLE)

        # Feathered blend: original preserved exactly outside the band.
        a = blend_alpha[:, :, None].astype(np.float32)
        final = (
            image.astype(np.float32) * (1.0 - a) + result.astype(np.float32) * a
        ).clip(0, 255).astype(np.uint8)

        # Requirement 7: Never modify pixels outside the intended compositing region.
        # The blend alpha may have tiny non-zero values far from the mask due to
        # Gaussian blur tail effects; enforce exact preservation where alpha is
        # below one LSB of uint8 (1/255), since those pixels are effectively outside
        # the compositing region and should match the original image exactly.
        eps = 1.0 / 255.0
        preserve = blend_alpha < eps
        if preserve.any():
            final[preserve] = image[preserve]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        to_write = final if alpha_channel is None else np.dstack([final, alpha_channel])
        success = cv2.imwrite(output_path, to_write)
        if not success:
            raise IOError(f"Failed to write result image to {output_path}")

        if debug is not None:
            overlay = image.copy()
            sel = hard_mask > 0
            overlay[sel] = (0.5 * overlay[sel] + (0, 127, 0)).astype(np.uint8)
            debug.update({
                "01_original": image,
                "02_original_mask": mask_gray,
                "03_mask_overlay": overlay,
                "07_final": final,
            })
            folder = os.path.join(self.debug_dir, os.path.splitext(os.path.basename(image_path))[0])
            os.makedirs(folder, exist_ok=True)
            for name, data in debug.items():
                cv2.imwrite(os.path.join(folder, name + ".png"), data)

        return output_path
