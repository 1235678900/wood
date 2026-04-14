from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.core.services.batch_service import BatchService
from src.core.services.review_service import ReviewService
from src.core.repositories.batch_repository import BatchRepository
from src.core.database.db import DatabaseManager
from src.core.utils.metrics import calculate_batch_drift_score


def test_calculate_batch_drift_score_is_zero_for_reference_means():
    score = calculate_batch_drift_score(
        batch_means={"rh": 0.48, "delta_e": 11.2, "tc": 4.8},
        reference_means={"rh": 0.48, "delta_e": 11.2, "tc": 4.8},
        reference_stds={"rh": 0.12, "delta_e": 2.0, "tc": 1.3},
    )

    assert score == pytest.approx(0.0)


def test_review_service_prioritizes_low_confidence_and_b_boundary():
    service = ReviewService(
        {
            "review": {
                "confidence_threshold": 0.72,
                "b_grade_priority_enabled": True,
                "drift_threshold": 1.8,
                "boundary_delta_e_margin": 1.2,
                "boundary_tc_margin": 0.8,
            }
        }
    )

    result = service.evaluate(
        pred_grade="B",
        pred_confidence=0.55,
        feature_delta_e=1.4,
        feature_tc=4.0,
        drift_score=0.5,
    )

    assert result["review_flag"] == 1
    assert result["review_priority"] >= 90
    assert "low_confidence" in result["review_reason"]
    assert "b_grade_boundary" in result["review_reason"]


def test_batch_service_build_summary_counts_and_drift(tmp_path):
    schema_path = PROJECT_ROOT / "src" / "core" / "database" / "schema.sql"
    db_manager = DatabaseManager(db_path=tmp_path / "app.db", schema_path=schema_path)
    db_manager.initialize()
    service = BatchService(
        batch_repository=BatchRepository(db_manager),
        config={
            "reference_stats": {
                "rh_mean": 0.48,
                "delta_e_mean": 11.2,
                "tc_mean": 4.8,
                "rh_std": 0.12,
                "delta_e_std": 2.0,
                "tc_std": 1.3,
            }
        },
    )

    summary = service.build_summary(
        batch_id="BATCH-001",
        samples=[
            {"pred_grade": "A", "pred_confidence": 0.9, "feature_rh": 0.6, "feature_delta_e": 9.5, "feature_tc": 3.1, "review_flag": 0},
            {"pred_grade": "B", "pred_confidence": 0.65, "feature_rh": 0.46, "feature_delta_e": 11.8, "feature_tc": 4.7, "review_flag": 1},
            {"pred_grade": "C", "pred_confidence": 0.58, "feature_rh": 0.31, "feature_delta_e": 14.0, "feature_tc": 5.9, "review_flag": 1},
        ],
    )

    assert summary["total_count"] == 3
    assert summary["grade_a_count"] == 1
    assert summary["grade_b_count"] == 1
    assert summary["grade_c_count"] == 1
    assert summary["review_count"] == 2
    assert summary["drift_score"] > 0.0
