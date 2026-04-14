from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.utils.image_utils import read_image, save_mask_image


@dataclass(slots=True)
class SegmentationResult:
    mask: np.ndarray
    model_version: str
    confidence: float


class MockSegmentationModel:
    """Deterministic mock segmentation model for MVP demonstrations."""

    def __init__(self, model_version: str = "mock-seg-v1"):
        self.model_version = model_version

    def predict(self, image: str | Path | np.ndarray) -> SegmentationResult:
        if isinstance(image, (str, Path)):
            image_array = read_image(image)
        else:
            image_array = image

        red_channel = image_array[:, :, 0].astype(np.float32)
        green_channel = image_array[:, :, 1].astype(np.float32)
        blue_channel = image_array[:, :, 2].astype(np.float32)
        luminance = image_array.mean(axis=2).astype(np.float32)
        warmth = red_channel - (0.55 * green_channel + 0.45 * blue_channel)

        threshold = float(np.percentile(luminance, 46))
        warmth_gate = float(np.percentile(warmth, 58))
        base_mask = (luminance < threshold) | (warmth > warmth_gate)

        x_axis = np.linspace(-1.0, 1.0, image_array.shape[1], dtype=np.float32)
        center_prior = np.exp(-(x_axis**2) / 0.32)
        center_prior = np.tile(center_prior, (image_array.shape[0], 1))
        refined_mask = base_mask | ((warmth > warmth.mean()) & (center_prior > 0.45))
        mask = np.where(refined_mask, 255, 0)
        mask = mask.astype(np.uint8)

        foreground_ratio = float(mask.mean() / 255.0)
        confidence = float(max(0.68, min(0.96, 0.78 + abs(foreground_ratio - 0.45) * 0.24)))
        return SegmentationResult(mask=mask, model_version=self.model_version, confidence=confidence)

    def predict_and_save(
        self,
        image: str | Path | np.ndarray,
        output_path: str | Path,
    ) -> SegmentationResult:
        result = self.predict(image=image)
        save_mask_image(result.mask, output_path)
        return result
