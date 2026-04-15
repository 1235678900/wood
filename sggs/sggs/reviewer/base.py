from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from sggs.pipeline.evidence import EvidencePacket


class ReviewDecision(str, Enum):
    keep = "keep"
    upgrade = "upgrade"
    downgrade = "downgrade"


class ReviewResult(BaseModel):
    """Strict output schema for constrained reviewer."""

    decision: ReviewDecision
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1, max_length=500)


class BaseReviewer(ABC):
    """Interface for constrained reviewers."""

    @abstractmethod
    def review(self, packet: EvidencePacket) -> ReviewResult:
        """Review one packet and return strict closed-set output."""

    @staticmethod
    def apply_review(initial_label: str, decision: ReviewDecision, label_order: list[str]) -> str:
        """Apply keep/upgrade/downgrade on ordered labels."""
        if decision == ReviewDecision.keep:
            return initial_label

        if initial_label not in label_order:
            return initial_label

        idx = label_order.index(initial_label)
        if decision == ReviewDecision.upgrade:
            return label_order[min(idx + 1, len(label_order) - 1)]
        return label_order[max(idx - 1, 0)]


def reviewer_from_config(config: dict[str, Any]):
    """Factory helper for reviewer selection."""
    mode = str(config.get("mode", "mock")).lower()
    if mode == "mock":
        from sggs.reviewer.mock_reviewer import MockLLMReviewer

        return MockLLMReviewer()

    from sggs.reviewer.openai_reviewer import OpenAICompatibleReviewer

    return OpenAICompatibleReviewer(max_retries=int(config.get("max_retries", 2)))
