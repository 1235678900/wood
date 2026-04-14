from pathlib import Path
import sqlite3
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.core.database.db import DatabaseManager
from src.core.repositories.batch_repository import BatchRepository
from src.core.repositories.sample_repository import SampleRepository
from src.core.repositories.task_repository import TaskRepository


def test_init_database_creates_core_tables(tmp_path):
    db_path = tmp_path / "app.db"
    schema_path = PROJECT_ROOT / "src" / "core" / "database" / "schema.sql"

    manager = DatabaseManager(db_path=db_path, schema_path=schema_path)
    manager.initialize()

    assert db_path.exists()

    with sqlite3.connect(db_path) as connection:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    expected = {
        "samples",
        "batches",
        "tasks",
        "model_versions",
        "settings",
        "review_logs",
    }
    assert expected.issubset(names)


def test_repositories_roundtrip_sample_batch_and_task(tmp_path):
    db_path = tmp_path / "app.db"
    schema_path = PROJECT_ROOT / "src" / "core" / "database" / "schema.sql"

    manager = DatabaseManager(db_path=db_path, schema_path=schema_path)
    manager.initialize()

    batch_repository = BatchRepository(manager)
    sample_repository = SampleRepository(manager)
    task_repository = TaskRepository(manager)

    batch_repository.create("BATCH-001")
    sample_repository.create(
        {
            "sample_id": "SAMPLE-001",
            "batch_id": "BATCH-001",
            "image_path": "/tmp/demo.png",
            "mask_path": "/tmp/demo_mask.png",
            "created_at": "2026-03-17T10:00:00",
            "pred_grade": "B",
            "pred_confidence": 0.61,
            "feature_rh": 0.44,
            "feature_delta_e": 1.8,
            "feature_tc": 4.1,
            "review_flag": 1,
            "review_priority": 92,
            "review_status": "WAITING_REVIEW",
            "task_status": "WAITING_REVIEW",
            "model_version_seg": "mock-seg-v1",
            "model_version_cls": "mock-cls-v1",
            "remark": "b_grade_boundary",
        }
    )
    task_repository.create_task(
        {
            "task_id": "TASK-001",
            "sample_id": "SAMPLE-001",
            "batch_id": "BATCH-001",
            "task_type": "ANALYSIS",
            "task_status": "WAITING_REVIEW",
            "priority": 92,
            "created_at": "2026-03-17T10:00:00",
            "updated_at": "2026-03-17T10:00:00",
        }
    )

    sample = sample_repository.get_by_sample_id("SAMPLE-001")
    task = task_repository.get_by_task_id("TASK-001")
    batch = batch_repository.get_by_batch_id("BATCH-001")

    assert sample is not None and sample["review_priority"] == 92
    assert task is not None and task["task_status"] == "WAITING_REVIEW"
    assert batch is not None and batch["batch_id"] == "BATCH-001"
