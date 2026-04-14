from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from src.core.repositories.task_repository import TaskRepository


class TaskService:
    """Task state management helper."""

    def __init__(self, task_repository: TaskRepository):
        self.task_repository = task_repository

    def create_analysis_task(self, sample_id: str, batch_id: str, priority: int = 50) -> str:
        task_id = f"TASK-{datetime.now():%Y%m%d%H%M%S}-{uuid4().hex[:6].upper()}"
        timestamp = datetime.now().isoformat(timespec="seconds")
        self.task_repository.create_task(
            {
                "task_id": task_id,
                "sample_id": sample_id,
                "batch_id": batch_id,
                "task_type": "ANALYSIS",
                "task_status": "QUEUED",
                "priority": priority,
                "created_at": timestamp,
                "updated_at": timestamp,
            }
        )
        return task_id

    def update_status(self, task_id: str, status: str, error_message: str | None = None) -> None:
        self.task_repository.update_status(task_id, status, error_message=error_message)
