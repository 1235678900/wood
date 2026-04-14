from __future__ import annotations

from src.core.models.mock_grade_model import MockGradingModel
from src.core.models.mock_seg_model import MockSegmentationModel


class ModelService:
    """Model facade. Real models can replace the mock implementations later."""

    def __init__(self, config: dict):
        self.config = config
        self.segmentation_model = MockSegmentationModel(
            model_version=config["models"]["segmentation_version"]
        )
        self.grading_model = MockGradingModel(
            model_version=config["models"]["classification_version"]
        )

    def get_status(self) -> dict:
        return {
            "segmentation_version": self.segmentation_model.model_version,
            "classification_version": self.grading_model.model_version,
            "is_loaded": True,
            "validation_status": self.config["models"]["validation_status"],
        }
