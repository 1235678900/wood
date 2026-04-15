from __future__ import annotations

from src.core.contracts.decision import DecisionResult
from src.core.contracts.evidence import EvidencePacket
from src.core.services.review_service import ReviewService


class DecisionKernel:
    """Rule-first decision kernel that normalizes review routing outputs."""

    def __init__(self, review_service: ReviewService):
        self.review_service = review_service

    def decide(self, evidence: EvidencePacket) -> DecisionResult:
        review_result = self.review_service.evaluate(
            pred_grade=evidence.pred_grade,
            pred_confidence=evidence.pred_confidence,
            feature_delta_e=evidence.feature_delta_e,
            feature_tc=evidence.feature_tc,
            drift_score=evidence.drift_score,
            sample_id=evidence.sample_id,
        )
        return DecisionResult(
            review_flag=int(review_result["review_flag"]),
            review_priority=int(review_result["review_priority"]),
            review_reason=str(review_result["review_reason"]),
        )

