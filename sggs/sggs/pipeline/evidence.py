from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class EvidencePacket:
    """Unified evidence packet shared across pipeline stages."""

    sample_id: str
    feature_dict: dict[str, float]
    feature_vector: np.ndarray
    retrieved_cases: list[dict[str, Any]] = field(default_factory=list)
    decision_metadata: dict[str, Any] = field(default_factory=dict)
    initial_prediction: str | None = None
    final_prediction: str | None = None
    evidence_ids: list[str] = field(default_factory=list)

    def summary(self, max_cases: int = 3) -> dict[str, Any]:
        """Compact serializable summary for reviewer and logs."""
        top_cases = self.retrieved_cases[:max_cases]
        return {
            "sample_id": self.sample_id,
            "initial_prediction": self.initial_prediction,
            "final_prediction": self.final_prediction,
            "feature_dict": self.feature_dict,
            "retrieved_cases": top_cases,
            "decision_metadata": self.decision_metadata,
            "evidence_ids": self.evidence_ids,
        }
