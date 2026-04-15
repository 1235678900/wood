from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.contracts.decision import DecisionResult


@dataclass(slots=True)
class EvidencePacket:
    """Unified evidence object passed across analysis and decision layers."""

    sample_id: str
    batch_id: str
    image_path: Path
    mask_path: Path
    pred_grade: str
    pred_confidence: float
    feature_rh: float
    feature_delta_e: float
    feature_tc: float
    model_version_seg: str
    model_version_cls: str
    segmentation_confidence: float
    drift_score: float = 0.0

    def to_sample_record(self, decision: DecisionResult, created_at: str) -> dict:
        return {
            "sample_id": self.sample_id,
            "batch_id": self.batch_id,
            "image_path": str(self.image_path),
            "mask_path": str(self.mask_path),
            "created_at": created_at,
            "pred_grade": self.pred_grade,
            "pred_confidence": self.pred_confidence,
            "feature_rh": self.feature_rh,
            "feature_delta_e": self.feature_delta_e,
            "feature_tc": self.feature_tc,
            "review_flag": decision.review_flag,
            "review_priority": decision.review_priority,
            "review_status": decision.review_status,
            "task_status": decision.task_status,
            "model_version_seg": self.model_version_seg,
            "model_version_cls": self.model_version_cls,
            "remark": decision.review_reason,
        }

