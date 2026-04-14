from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.utils.image_utils import align_mask_to_image, read_image, read_mask_image
from src.core.utils.metrics import GRADE_RULE_BOUNDARIES, extract_feature_bundle


@dataclass(slots=True)
class GradingResult:
    pred_grade: str
    pred_confidence: float
    feature_rh: float
    feature_delta_e: float
    feature_tc: float
    model_version: str


class MockGradingModel:
    """Rule-based mock grading model with deterministic outputs."""

    def __init__(self, model_version: str = "mock-cls-v1"):
        self.model_version = model_version

    def predict(
        self,
        image: str | Path | np.ndarray,
        mask: str | Path | np.ndarray,
    ) -> GradingResult:
        image_array = read_image(image) if isinstance(image, (str, Path)) else image
        if isinstance(mask, (str, Path)):
            mask_array = read_mask_image(mask)
        else:
            mask_array = mask
        mask_array = align_mask_to_image(mask_array, image_array.shape)

        feature_bundle = extract_feature_bundle(image_array, mask_array)
        feature_rh = feature_bundle.heartwood_ratio
        feature_delta_e = feature_bundle.delta_e_star
        feature_tc = feature_bundle.texture_contrast

        pred_grade = self._predict_grade(feature_rh, feature_delta_e, feature_tc)
        pred_confidence = self._predict_confidence(pred_grade, feature_rh, feature_delta_e, feature_tc)

        return GradingResult(
            pred_grade=pred_grade,
            pred_confidence=pred_confidence,
            feature_rh=feature_rh,
            feature_delta_e=feature_delta_e,
            feature_tc=feature_tc,
            model_version=self.model_version,
        )

    @staticmethod
    def _predict_grade(feature_rh: float, feature_delta_e: float, feature_tc: float) -> str:
        a_votes = sum(
            [
                feature_rh >= GRADE_RULE_BOUNDARIES["a"]["rh_min"],
                feature_delta_e <= GRADE_RULE_BOUNDARIES["a"]["delta_e_max"],
                feature_tc <= GRADE_RULE_BOUNDARIES["a"]["tc_max"],
            ]
        )
        c_votes = sum(
            [
                feature_rh <= GRADE_RULE_BOUNDARIES["c"]["rh_max"],
                feature_delta_e >= GRADE_RULE_BOUNDARIES["c"]["delta_e_min"],
                feature_tc >= GRADE_RULE_BOUNDARIES["c"]["tc_min"],
            ]
        )
        if a_votes >= 2 and c_votes == 0:
            return "A"
        if c_votes >= 2:
            return "C"
        return "B"

    @staticmethod
    def _predict_confidence(
        pred_grade: str,
        feature_rh: float,
        feature_delta_e: float,
        feature_tc: float,
    ) -> float:
        if pred_grade == "A":
            margins = [
                (feature_rh - GRADE_RULE_BOUNDARIES["a"]["rh_min"]) / 0.22,
                (GRADE_RULE_BOUNDARIES["a"]["delta_e_max"] - feature_delta_e) / 4.0,
                (GRADE_RULE_BOUNDARIES["a"]["tc_max"] - feature_tc) / 1.8,
            ]
            margin = min(margins)
        elif pred_grade == "C":
            margins = [
                (GRADE_RULE_BOUNDARIES["c"]["rh_max"] - feature_rh) / 0.22,
                (feature_delta_e - GRADE_RULE_BOUNDARIES["c"]["delta_e_min"]) / 4.0,
                (feature_tc - GRADE_RULE_BOUNDARIES["c"]["tc_min"]) / 2.0,
            ]
            margin = max(margins)
        else:
            closeness = 1.0 - max(
                abs(feature_rh - 0.46) / 0.18,
                abs(feature_delta_e - 12.5) / 2.4,
                abs(feature_tc - 5.1) / 1.4,
            )
            margin = max(0.0, closeness)

        confidence = 0.56 + max(0.0, min(1.0, margin)) * 0.34
        return float(max(0.38, min(0.97, confidence)))
