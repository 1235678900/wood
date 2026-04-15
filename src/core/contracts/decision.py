from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DecisionResult:
    """Normalized decision output for review routing."""

    review_flag: int
    review_priority: int
    review_reason: str

    @property
    def review_status(self) -> str:
        return "WAITING_REVIEW" if self.review_flag else "AUTO_PASS"

    @property
    def task_status(self) -> str:
        return "WAITING_REVIEW" if self.review_flag else "COMPLETED"

