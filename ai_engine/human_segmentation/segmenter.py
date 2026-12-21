"""Human body segmentation using MediaPipe ImageSegmenter (SelfieSegmenter)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

from backend.core.config import get_settings


@dataclass
class SegmentationResult:
    mask: np.ndarray  # (H, W) uint8 {0, 1}
    foreground_ratio: float
    bbox_norm: Tuple[float, float, float, float]  # x_min, y_min, x_max, y_max
    slice_widths_norm: List[float]  # 12 horizontal body width measurements from top to bottom


class HumanSegmenter:
    """Segments human subject from background and computes silhouette width profile."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.model_path = model_path or (
            settings.resolve_path(settings.mediapipe_models_dir) / "selfie_segmenter.tflite"
        )
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe segmenter not found at {self.model_path}. "
                "Download selfie_segmenter.tflite into .cache/mediapipe/."
            )

    def _create_segmenter(self) -> mp_vision.ImageSegmenter:
        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            output_confidence_masks=True,
        )
        return mp_vision.ImageSegmenter.create_from_options(options)

    def segment(self, image: Image.Image) -> SegmentationResult:
        rgb = np.ascontiguousarray(np.array(image.convert("RGB"), dtype=np.uint8))
        h, w, _ = rgb.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._create_segmenter() as segmenter:
            res = segmenter.segment(mp_image)

        if res.confidence_masks:
            # Index 0 or 1 depending on model output count (selfie_segmenter has 1 person mask or [bg, fg])
            idx = 1 if len(res.confidence_masks) > 1 else 0
            conf = res.confidence_masks[idx].numpy_view()
            mask = (conf > 0.45).astype(np.uint8)
        elif res.category_mask is not None:
            cat = res.category_mask.numpy_view()
            mask = (cat > 0).astype(np.uint8)
        else:
            mask = np.zeros((h, w), dtype=np.uint8)

        # Keep largest connected component to remove small background noise
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_label = 1 + int(np.argmax(areas))
            mask = (labels == best_label).astype(np.uint8)

        fg_ratio = float(np.mean(mask))
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return SegmentationResult(
                mask=mask,
                foreground_ratio=0.0,
                bbox_norm=(0.0, 0.0, 0.0, 0.0),
                slice_widths_norm=[0.0] * 12,
            )

        x0, x1 = int(np.min(xs)), int(np.max(xs))
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        bbox = (x0 / w, y0 / h, x1 / w, y1 / h)

        # Compute 12 horizontal silhouette widths normalized by silhouette height (y1 - y0)
        sil_h = max(1, y1 - y0)
        widths: List[float] = []
        for i in range(12):
            frac0 = i / 12.0
            frac1 = (i + 1) / 12.0
            ry0 = y0 + int(frac0 * sil_h)
            ry1 = max(ry0 + 1, y0 + int(frac1 * sil_h))
            band = mask[ry0:ry1, :]
            row_widths = np.sum(band, axis=1)
            widths.append(round(float(np.median(row_widths) / sil_h), 4))

        return SegmentationResult(
            mask=mask,
            foreground_ratio=fg_ratio,
            bbox_norm=bbox,
            slice_widths_norm=widths,
        )
