from pathlib import Path
import sqlite3
import sys

import numpy as np
from PIL import Image
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.core.database.db import DatabaseManager
from src.core.repositories.batch_repository import BatchRepository
from src.core.repositories.sample_repository import SampleRepository
from src.core.repositories.task_repository import TaskRepository
from src.core.services.analysis_service import AnalysisService
from src.core.services.batch_service import BatchService
from src.core.services.model_service import ModelService
from src.core.services.review_service import ReviewService


@pytest.fixture()
def system_context(tmp_path):
    schema_path = PROJECT_ROOT / "src" / "core" / "database" / "schema.sql"
    db_path = tmp_path / "acceptance.db"
    db_manager = DatabaseManager(db_path=db_path, schema_path=schema_path)
    db_manager.initialize()

    config = {
        "review": {
            "confidence_threshold": 0.72,
            "b_grade_priority_enabled": True,
            "drift_threshold": 1.8,
            "boundary_delta_e_margin": 1.2,
            "boundary_tc_margin": 0.8,
            "high_drift_review_ratio": 1.0,
        },
        "models": {
            "segmentation_version": "mock-seg-v1",
            "classification_version": "mock-cls-v1",
            "validation_status": "MOCK_READY",
        },
        "reference_stats": {
            "rh_mean": 0.48,
            "delta_e_mean": 11.2,
            "tc_mean": 4.8,
            "rh_std": 0.12,
            "delta_e_std": 2.0,
            "tc_std": 1.3,
        },
    }

    batch_repository = BatchRepository(db_manager)
    sample_repository = SampleRepository(db_manager)
    task_repository = TaskRepository(db_manager)
    review_service = ReviewService(config)
    model_service = ModelService(config)
    analysis_service = AnalysisService(
        model_service=model_service,
        review_service=review_service,
        sample_repository=sample_repository,
    )
    batch_service = BatchService(batch_repository=batch_repository, config=config)

    return {
        "tmp_path": tmp_path,
        "db_manager": db_manager,
        "config": config,
        "batch_repository": batch_repository,
        "sample_repository": sample_repository,
        "task_repository": task_repository,
        "review_service": review_service,
        "analysis_service": analysis_service,
        "batch_service": batch_service,
    }


def _make_demo_board(path: Path, base_rgb=(176, 138, 98), core_rgb=(106, 68, 40)) -> Path:
    image = np.zeros((72, 180, 3), dtype=np.uint8)
    image[:, :] = base_rgb
    image[:, 48:118] = core_rgb
    image[14:28, 126:146] = [88, 54, 34]
    Image.fromarray(image).save(path)
    return path


def test_acceptance_database_initialization(system_context):
    db_path = system_context["db_manager"].db_path
    assert db_path.exists()

    with sqlite3.connect(db_path) as connection:
        table_names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    assert {
        "samples",
        "batches",
        "tasks",
        "model_versions",
        "settings",
        "review_logs",
    }.issubset(table_names)


def test_acceptance_sample_insert(system_context):
    batch_repository = system_context["batch_repository"]
    sample_repository = system_context["sample_repository"]
    batch_repository.create("BATCH-ACPT-001")

    sample_repository.create(
        {
            "sample_id": "SAMPLE-ACPT-001",
            "batch_id": "BATCH-ACPT-001",
            "image_path": "/tmp/board.png",
            "mask_path": "/tmp/board_mask.png",
            "created_at": "2026-03-18T09:00:00",
            "pred_grade": "B",
            "pred_confidence": 0.66,
            "feature_rh": 0.45,
            "feature_delta_e": 12.1,
            "feature_tc": 4.9,
            "review_flag": 1,
            "review_priority": 88,
            "review_status": "WAITING_REVIEW",
            "task_status": "WAITING_REVIEW",
            "model_version_seg": "mock-seg-v1",
            "model_version_cls": "mock-cls-v1",
            "remark": "acceptance_insert",
        }
    )

    saved = sample_repository.get_by_sample_id("SAMPLE-ACPT-001")
    assert saved is not None
    assert saved["batch_id"] == "BATCH-ACPT-001"
    assert saved["pred_grade"] == "B"
    assert saved["review_priority"] == 88


def test_acceptance_mock_analysis_flow(system_context):
    batch_repository = system_context["batch_repository"]
    analysis_service = system_context["analysis_service"]
    sample_repository = system_context["sample_repository"]
    tmp_path = system_context["tmp_path"]

    batch_repository.create("BATCH-ANALYSIS-001")
    image_path = _make_demo_board(tmp_path / "analysis_board.png")

    record = analysis_service.analyze_sample(
        sample_id="SAMPLE-ANALYSIS-001",
        batch_id="BATCH-ANALYSIS-001",
        image_path=image_path,
        mask_dir=tmp_path / "masks",
    )

    saved = sample_repository.get_by_sample_id("SAMPLE-ANALYSIS-001")
    assert saved is not None
    assert Path(saved["mask_path"]).exists()
    assert 0.0 <= record["pred_confidence"] <= 1.0
    assert record["pred_grade"] in {"A", "B", "C"}
    assert record["feature_rh"] > 0.0


def test_acceptance_review_rules(system_context):
    review_service = system_context["review_service"]

    low_conf = review_service.evaluate(
        pred_grade="A",
        pred_confidence=0.51,
        feature_delta_e=9.8,
        feature_tc=3.7,
        sample_id="SAMPLE-RULE-001",
    )
    assert low_conf["review_flag"] == 1
    assert "low_confidence" in low_conf["review_reason"]

    boundary_b = review_service.evaluate(
        pred_grade="B",
        pred_confidence=0.8,
        feature_delta_e=10.9,
        feature_tc=4.6,
        sample_id="SAMPLE-RULE-002",
    )
    assert boundary_b["review_flag"] == 1
    assert boundary_b["review_priority"] >= 90
    assert "b_grade_boundary" in boundary_b["review_reason"]


def test_acceptance_batch_statistics(system_context):
    batch_repository = system_context["batch_repository"]
    batch_service = system_context["batch_service"]

    batch_repository.create("BATCH-STATS-001")
    summary = batch_service.summarize_and_persist(
        batch_id="BATCH-STATS-001",
        samples=[
            {"pred_grade": "A", "pred_confidence": 0.93, "feature_rh": 0.58, "feature_delta_e": 9.5, "feature_tc": 3.9, "review_flag": 0},
            {"pred_grade": "B", "pred_confidence": 0.74, "feature_rh": 0.48, "feature_delta_e": 11.8, "feature_tc": 4.9, "review_flag": 1},
            {"pred_grade": "C", "pred_confidence": 0.61, "feature_rh": 0.30, "feature_delta_e": 15.4, "feature_tc": 6.5, "review_flag": 1},
        ],
    )

    saved = batch_repository.get_by_batch_id("BATCH-STATS-001")
    assert summary["total_count"] == 3
    assert summary["review_count"] == 2
    assert saved is not None
    assert saved["grade_a_count"] == 1
    assert saved["grade_b_count"] == 1
    assert saved["grade_c_count"] == 1


def test_acceptance_data_update(system_context):
    batch_repository = system_context["batch_repository"]
    sample_repository = system_context["sample_repository"]
    task_repository = system_context["task_repository"]

    batch_repository.create("BATCH-UPDATE-001")
    sample_repository.create(
        {
            "sample_id": "SAMPLE-UPDATE-001",
            "batch_id": "BATCH-UPDATE-001",
            "image_path": "/tmp/update.png",
            "mask_path": "/tmp/update_mask.png",
            "created_at": "2026-03-18T09:30:00",
            "pred_grade": "B",
            "pred_confidence": 0.63,
            "feature_rh": 0.43,
            "feature_delta_e": 12.3,
            "feature_tc": 5.0,
            "review_flag": 1,
            "review_priority": 86,
            "review_status": "WAITING_REVIEW",
            "task_status": "WAITING_REVIEW",
            "model_version_seg": "mock-seg-v1",
            "model_version_cls": "mock-cls-v1",
            "remark": "before_update",
        }
    )
    task_repository.create_task(
        {
            "task_id": "TASK-UPDATE-001",
            "sample_id": "SAMPLE-UPDATE-001",
            "batch_id": "BATCH-UPDATE-001",
            "task_type": "REVIEW",
            "task_status": "WAITING_REVIEW",
            "priority": 86,
        }
    )

    sample_repository.update_human_label(
        sample_id="SAMPLE-UPDATE-001",
        human_label="A",
        review_status="REVIEWED",
        remark="manual_override",
    )
    sample_repository.update_task_status("SAMPLE-UPDATE-001", "REVIEWED")
    task_repository.update_status("TASK-UPDATE-001", "REVIEWED")

    updated_sample = sample_repository.get_by_sample_id("SAMPLE-UPDATE-001")
    updated_task = task_repository.get_by_task_id("TASK-UPDATE-001")

    assert updated_sample is not None
    assert updated_sample["human_label"] == "A"
    assert updated_sample["review_status"] == "REVIEWED"
    assert updated_sample["task_status"] == "REVIEWED"
    assert updated_sample["remark"] == "manual_override"
    assert updated_task is not None
    assert updated_task["task_status"] == "REVIEWED"
