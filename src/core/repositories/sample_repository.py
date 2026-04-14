from __future__ import annotations

from datetime import datetime

from src.core.database.db import DatabaseManager


class SampleRepository:
    """Persistence wrapper for sample records."""

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def create(self, sample: dict) -> None:
        created_at = sample.get("created_at") or datetime.now().isoformat(timespec="seconds")
        self.db_manager.execute(
            """
            INSERT OR REPLACE INTO samples (
                sample_id, batch_id, image_path, mask_path, created_at, pred_grade,
                pred_confidence, feature_rh, feature_delta_e, feature_tc,
                review_flag, review_priority, human_label, review_status, task_status,
                model_version_seg, model_version_cls, remark
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample["sample_id"],
                sample.get("batch_id"),
                sample["image_path"],
                sample.get("mask_path"),
                created_at,
                sample.get("pred_grade"),
                sample.get("pred_confidence", 0.0),
                sample.get("feature_rh", 0.0),
                sample.get("feature_delta_e", 0.0),
                sample.get("feature_tc", 0.0),
                sample.get("review_flag", 0),
                sample.get("review_priority", 0),
                sample.get("human_label"),
                sample.get("review_status", "PENDING"),
                sample.get("task_status", "PENDING"),
                sample.get("model_version_seg"),
                sample.get("model_version_cls"),
                sample.get("remark"),
            ),
        )

    def get_by_sample_id(self, sample_id: str) -> dict | None:
        return self.db_manager.fetch_one(
            """
            SELECT * FROM samples
            WHERE sample_id = ?
            """,
            (sample_id,),
        )

    def list_samples(
        self,
        batch_id: str | None = None,
        pred_grade: str | None = None,
        review_flag: int | None = None,
        review_status: str | None = None,
        human_label_state: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        conditions: list[str] = []
        params: list[object] = []

        if batch_id:
            conditions.append("batch_id = ?")
            params.append(batch_id)
        if pred_grade:
            conditions.append("pred_grade = ?")
            params.append(pred_grade)
        if review_flag is not None:
            conditions.append("review_flag = ?")
            params.append(review_flag)
        if review_status:
            conditions.append("review_status = ?")
            params.append(review_status)
        if human_label_state == "labeled":
            conditions.append("human_label IS NOT NULL AND human_label != ''")
        elif human_label_state == "unlabeled":
            conditions.append("(human_label IS NULL OR human_label = '')")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        return self.db_manager.fetch_all(
            f"""
            SELECT * FROM samples
            {where_clause}
            ORDER BY review_priority DESC, datetime(created_at) DESC, id DESC
            LIMIT ?
            """,
            tuple(params + [limit]),
        )

    def list_recent(self, limit: int = 10) -> list[dict]:
        return self.db_manager.fetch_all(
            """
            SELECT * FROM samples
            ORDER BY datetime(created_at) DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        )

    def list_review_queue(self, limit: int = 100) -> list[dict]:
        return self.db_manager.fetch_all(
            """
            SELECT * FROM samples
            WHERE review_flag = 1
            ORDER BY review_priority DESC, datetime(created_at) DESC
            LIMIT ?
            """,
            (limit,),
        )

    def count_review_queue(self) -> int:
        row = self.db_manager.fetch_one(
            "SELECT COUNT(*) AS count FROM samples WHERE review_flag = 1"
        )
        return int(row["count"]) if row else 0

    def count_by_grade(self) -> dict[str, int]:
        rows = self.db_manager.fetch_all(
            """
            SELECT COALESCE(pred_grade, 'UNKNOWN') AS grade, COUNT(*) AS count
            FROM samples
            GROUP BY pred_grade
            """
        )
        counts = {"A": 0, "B": 0, "C": 0, "UNKNOWN": 0}
        for row in rows:
            counts[row["grade"]] = int(row["count"])
        return counts

    def update_human_label(
        self,
        sample_id: str,
        human_label: str,
        review_status: str = "REVIEWED",
        remark: str | None = None,
    ) -> None:
        self.db_manager.execute(
            """
            UPDATE samples
            SET human_label = ?,
                review_status = ?,
                task_status = CASE
                    WHEN ? = 'REVIEWED' THEN 'REVIEWED'
                    ELSE task_status
                END,
                remark = COALESCE(?, remark)
            WHERE sample_id = ?
            """,
            (human_label, review_status, review_status, remark, sample_id),
        )

    def update_task_status(self, sample_id: str, task_status: str) -> None:
        self.db_manager.execute(
            """
            UPDATE samples
            SET task_status = ?
            WHERE sample_id = ?
            """,
            (task_status, sample_id),
        )

    def dashboard_snapshot(self) -> dict:
        row = self.db_manager.fetch_one(
            """
            SELECT
                COUNT(*) AS total_samples,
                SUM(CASE WHEN review_flag = 1 THEN 1 ELSE 0 END) AS review_samples,
                AVG(CASE WHEN pred_confidence IS NOT NULL THEN pred_confidence END) AS mean_confidence
            FROM samples
            """
        ) or {}
        snapshot = {key: row.get(key) for key in ("total_samples", "review_samples", "mean_confidence")}
        snapshot["total_samples"] = int(snapshot.get("total_samples") or 0)
        snapshot["review_samples"] = int(snapshot.get("review_samples") or 0)
        snapshot["mean_confidence"] = float(snapshot.get("mean_confidence") or 0.0)
        snapshot["grade_counts"] = self.count_by_grade()
        return snapshot
