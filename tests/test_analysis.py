from pathlib import Path
import sys

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.core.database.db import DatabaseManager
from src.core.models.mock_grade_model import MockGradingModel
from src.core.repositories.batch_repository import BatchRepository
from src.core.repositories.sample_repository import SampleRepository
from src.core.services.analysis_service import AnalysisService
from src.core.services.model_service import ModelService
from src.core.services.review_service import ReviewService
from src.core.utils.image_utils import find_image_mask_pairs


def _build_config(tmp_path: Path) -> dict:
    return {
        "review": {
            "confidence_threshold": 0.95,
            "b_grade_priority_enabled": True,
            "drift_threshold": 1.8,
            "boundary_delta_e_margin": 1.2,
            "boundary_tc_margin": 0.8,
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
        "paths": {
            "mask_dir": str(tmp_path / "masks"),
        },
    }


def test_mock_grading_model_returns_supported_grade_and_features():
    image = np.full((80, 160, 3), 170, dtype=np.uint8)
    mask = np.zeros((80, 160), dtype=np.uint8)
    mask[:, :72] = 255

    model = MockGradingModel(model_version="mock-cls-v1")
    result = model.predict(image=image, mask=mask)

    assert result.pred_grade in {"A", "B", "C"}
    assert 0.0 <= result.pred_confidence <= 1.0
    assert 0.0 <= result.feature_rh <= 1.0
    assert result.model_version == "mock-cls-v1"


def test_find_image_mask_pairs_matches_suffix_and_plain_name(tmp_path):
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir()
    masks_dir.mkdir()

    Image.new("RGB", (10, 8), color=(180, 140, 100)).save(images_dir / "a.png")
    Image.new("RGB", (10, 8), color=(160, 120, 90)).save(images_dir / "b.jpg")
    Image.new("L", (10, 8), color=255).save(masks_dir / "a_mask.png")
    Image.new("L", (10, 8), color=255).save(masks_dir / "b.jpg")

    pairs = find_image_mask_pairs(images_dir=images_dir, masks_dir=masks_dir)

    assert [(image.name, mask.name) for image, mask in pairs] == [
        ("a.png", "a_mask.png"),
        ("b.jpg", "b.jpg"),
    ]


def test_analysis_service_persists_record_and_generates_mask(tmp_path):
    schema_path = PROJECT_ROOT / "src" / "core" / "database" / "schema.sql"
    db_path = tmp_path / "app.db"
    db_manager = DatabaseManager(db_path=db_path, schema_path=schema_path)
    db_manager.initialize()

    image_path = tmp_path / "board.png"
    image = np.zeros((64, 120, 3), dtype=np.uint8)
    image[:, :] = [178, 140, 98]
    image[:, 25:78] = [112, 70, 42]
    Image.fromarray(image).save(image_path)

    config = _build_config(tmp_path)
    BatchRepository(db_manager).create("BATCH-001")
    sample_repository = SampleRepository(db_manager)
    analysis_service = AnalysisService(
        model_service=ModelService(config),
        review_service=ReviewService(config),
        sample_repository=sample_repository,
    )

    record = analysis_service.analyze_sample(
        sample_id="SAMPLE-001",
        batch_id="BATCH-001",
        image_path=image_path,
        mask_dir=tmp_path / "masks",
    )

    saved = sample_repository.get_by_sample_id("SAMPLE-001")
    assert saved is not None
    assert saved["sample_id"] == "SAMPLE-001"
    assert Path(saved["mask_path"]).exists()
    assert record["pred_grade"] in {"A", "B", "C"}
    assert record["task_status"] in {"COMPLETED", "WAITING_REVIEW"}
