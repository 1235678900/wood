from __future__ import annotations

from hashlib import md5

from src.core.utils.metrics import GRADE_RULE_BOUNDARIES


class ReviewService:
    """Encapsulate configurable review queue rules."""

    def __init__(self, config: dict):
        review_config = config["review"]
        self.confidence_threshold = float(review_config["confidence_threshold"])
        self.b_grade_priority_enabled = bool(review_config["b_grade_priority_enabled"])
        self.drift_threshold = float(review_config["drift_threshold"])
        self.boundary_delta_e_margin = float(review_config["boundary_delta_e_margin"])
        self.boundary_tc_margin = float(review_config["boundary_tc_margin"])
        self.base_review_ratio = float(review_config.get("base_review_ratio", 0.2))
        self.high_drift_review_ratio = float(review_config.get("high_drift_review_ratio", 0.45))

    def evaluate(
        self,
        pred_grade: str,
        pred_confidence: float,
        feature_delta_e: float,
        feature_tc: float,
        drift_score: float = 0.0,
        sample_id: str | None = None,
    ) -> dict:
        review_flag = 0
        review_priority = 0
        reasons: list[str] = []

        if pred_confidence < self.confidence_threshold:
            review_flag = 1
            review_priority = max(review_priority, 80)
            reasons.append("low_confidence")

        delta_e_boundary = (
            abs(feature_delta_e - GRADE_RULE_BOUNDARIES["a"]["delta_e_max"]) <= self.boundary_delta_e_margin
            or abs(feature_delta_e - GRADE_RULE_BOUNDARIES["c"]["delta_e_min"]) <= self.boundary_delta_e_margin
        )
        tc_boundary = (
            abs(feature_tc - GRADE_RULE_BOUNDARIES["a"]["tc_max"]) <= self.boundary_tc_margin
            or abs(feature_tc - GRADE_RULE_BOUNDARIES["c"]["tc_min"]) <= self.boundary_tc_margin
        )
        if self.b_grade_priority_enabled and pred_grade == "B" and (delta_e_boundary or tc_boundary):
            review_flag = 1
            review_priority = max(review_priority, 90)
            reasons.append("b_grade_boundary")

        if drift_score > self.drift_threshold and self._selected_for_drift_sampling(sample_id):
            review_flag = 1
            review_priority = max(review_priority, 75)
            reasons.append("batch_drift_sampling")

        return {
            "review_flag": review_flag,
            "review_priority": review_priority,
            "review_reason": ",".join(reasons) if reasons else "auto_pass",
        }

    def _selected_for_drift_sampling(self, sample_id: str | None) -> bool:
        if not sample_id:
            return True
        digest = md5(sample_id.encode("utf-8"), usedforsecurity=False).hexdigest()
        ratio = int(digest[:8], 16) / 0xFFFFFFFF
        return ratio <= self.high_drift_review_ratio
