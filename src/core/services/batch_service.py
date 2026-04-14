from __future__ import annotations

from datetime import datetime

from src.core.repositories.batch_repository import BatchRepository
from src.core.utils.metrics import calculate_batch_drift_score


class BatchService:
    """Batch lifecycle and summary calculations."""

    def __init__(self, batch_repository: BatchRepository, config: dict):
        self.batch_repository = batch_repository
        self.config = config

    def create_batch_id(self) -> str:
        return f"BATCH-{datetime.now():%Y%m%d-%H%M%S}"

    def create_batch(self, batch_id: str | None = None) -> str:
        final_batch_id = batch_id or self.create_batch_id()
        self.batch_repository.create(final_batch_id)
        return final_batch_id

    def build_summary(self, batch_id: str, samples: list[dict]) -> dict:
        total_count = len(samples)
        grade_a_count = sum(1 for item in samples if item.get("pred_grade") == "A")
        grade_b_count = sum(1 for item in samples if item.get("pred_grade") == "B")
        grade_c_count = sum(1 for item in samples if item.get("pred_grade") == "C")
        review_count = sum(1 for item in samples if item.get("review_flag") == 1)
        mean_confidence = (
            sum(float(item.get("pred_confidence", 0.0)) for item in samples) / total_count
            if total_count
            else 0.0
        )

        batch_means = {
            "rh": sum(float(item.get("feature_rh", 0.0)) for item in samples) / total_count
            if total_count
            else 0.0,
            "delta_e": sum(float(item.get("feature_delta_e", 0.0)) for item in samples) / total_count
            if total_count
            else 0.0,
            "tc": sum(float(item.get("feature_tc", 0.0)) for item in samples) / total_count
            if total_count
            else 0.0,
        }

        drift_score = calculate_batch_drift_score(
            batch_means=batch_means,
            reference_means={
                "rh": self.config["reference_stats"]["rh_mean"],
                "delta_e": self.config["reference_stats"]["delta_e_mean"],
                "tc": self.config["reference_stats"]["tc_mean"],
            },
            reference_stds={
                "rh": self.config["reference_stats"]["rh_std"],
                "delta_e": self.config["reference_stats"]["delta_e_std"],
                "tc": self.config["reference_stats"]["tc_std"],
            },
        )
        drift_threshold = float(self.config.get("review", {}).get("drift_threshold", 999999))
        return {
            "batch_id": batch_id,
            "total_count": total_count,
            "grade_a_count": grade_a_count,
            "grade_b_count": grade_b_count,
            "grade_c_count": grade_c_count,
            "review_count": review_count,
            "mean_confidence": round(mean_confidence, 4),
            "drift_score": round(drift_score, 4),
            "status": "DRIFT_ALERT" if drift_score > drift_threshold else "OPEN",
        }

    def summarize_and_persist(self, batch_id: str, samples: list[dict]) -> dict:
        summary = self.build_summary(batch_id=batch_id, samples=samples)
        self.batch_repository.upsert_summary(summary)
        return summary
