from __future__ import annotations

from datetime import datetime

from src.core.database.db import DatabaseManager


class TaskRepository:
    """Persistence wrapper for task board data."""

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def create_task(self, task: dict) -> None:
        timestamp = datetime.now().isoformat(timespec="seconds")
        self.db_manager.execute(
            """
            INSERT OR REPLACE INTO tasks (
                task_id, sample_id, batch_id, task_type, task_status,
                priority, error_message, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task["task_id"],
                task.get("sample_id"),
                task.get("batch_id"),
                task.get("task_type", "ANALYSIS"),
                task.get("task_status", "PENDING"),
                task.get("priority", 50),
                task.get("error_message"),
                task.get("created_at") or timestamp,
                task.get("updated_at") or timestamp,
            ),
        )

    def get_by_task_id(self, task_id: str) -> dict | None:
        return self.db_manager.fetch_one(
            """
            SELECT * FROM tasks
            WHERE task_id = ?
            """,
            (task_id,),
        )

    def update_status(self, task_id: str, task_status: str, error_message: str | None = None) -> None:
        self.db_manager.execute(
            """
            UPDATE tasks
            SET task_status = ?, error_message = ?, updated_at = CURRENT_TIMESTAMP
            WHERE task_id = ?
            """,
            (task_status, error_message, task_id),
        )

    def list_by_status(self, task_status: str, limit: int = 100) -> list[dict]:
        return self.db_manager.fetch_all(
            """
            SELECT * FROM tasks
            WHERE task_status = ?
            ORDER BY priority DESC, datetime(updated_at) DESC, id DESC
            LIMIT ?
            """,
            (task_status, limit),
        )

    def list_recent(self, limit: int = 10) -> list[dict]:
        return self.db_manager.fetch_all(
            """
            SELECT * FROM tasks
            ORDER BY datetime(updated_at) DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        )

    def count_alerts(self) -> int:
        row = self.db_manager.fetch_one(
            """
            SELECT COUNT(*) AS count
            FROM tasks
            WHERE task_status IN ('FAILED', 'TIMEOUT')
            """
        )
        return int(row["count"]) if row else 0
