from __future__ import annotations

from src.core.database.db import DatabaseManager


class BatchRepository:
    """Persistence wrapper for batch summaries."""

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def create(self, batch_id: str, status: str = "OPEN") -> None:
        self.db_manager.execute(
            """
            INSERT OR IGNORE INTO batches (batch_id, status)
            VALUES (?, ?)
            """,
            (batch_id, status),
        )

    def get_by_batch_id(self, batch_id: str) -> dict | None:
        return self.db_manager.fetch_one(
            """
            SELECT * FROM batches
            WHERE batch_id = ?
            """,
            (batch_id,),
        )

    def upsert_summary(self, summary: dict) -> None:
        self.db_manager.execute(
            """
            INSERT INTO batches (
                batch_id, total_count, grade_a_count, grade_b_count, grade_c_count,
                review_count, mean_confidence, drift_score, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id) DO UPDATE SET
                total_count=excluded.total_count,
                grade_a_count=excluded.grade_a_count,
                grade_b_count=excluded.grade_b_count,
                grade_c_count=excluded.grade_c_count,
                review_count=excluded.review_count,
                mean_confidence=excluded.mean_confidence,
                drift_score=excluded.drift_score,
                status=excluded.status
            """,
            (
                summary["batch_id"],
                summary.get("total_count", 0),
                summary.get("grade_a_count", 0),
                summary.get("grade_b_count", 0),
                summary.get("grade_c_count", 0),
                summary.get("review_count", 0),
                summary.get("mean_confidence", 0.0),
                summary.get("drift_score", 0.0),
                summary.get("status", "OPEN"),
            ),
        )

    def update_status(self, batch_id: str, status: str) -> None:
        self.db_manager.execute(
            """
            UPDATE batches
            SET status = ?
            WHERE batch_id = ?
            """,
            (status, batch_id),
        )

    def list_batches(self, limit: int = 100) -> list[dict]:
        return self.db_manager.fetch_all(
            """
            SELECT * FROM batches
            ORDER BY datetime(created_at) DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        )

    def count_batches(self) -> int:
        row = self.db_manager.fetch_one("SELECT COUNT(*) AS count FROM batches")
        return int(row["count"]) if row else 0
