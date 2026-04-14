from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TaskMessage:
    batch_id: str
    sample_id: str
    timestamp: str
    pred_grade: str | None = None
    confidence: float | None = None
    review_flag: int = 0
    status: str = "PENDING"
