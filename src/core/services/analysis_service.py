from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.core.repositories.sample_repository import SampleRepository
from src.core.services.model_service import ModelService
from src.core.services.review_service import ReviewService
from src.core.utils.file_utils import ensure_directory
from src.core.utils.image_utils import find_image_files


class AnalysisService:
    """Coordinate segmentation, grading and review routing."""

    def __init__(
        self,
        model_service: ModelService,
        review_service: ReviewService,
        sample_repository: SampleRepository | None = None,
    ):
        self.model_service = model_service
        self.review_service = review_service
        self.sample_repository = sample_repository

    @staticmethod
    def generate_sample_id(batch_id: str, index: int | None = None) -> str:
        suffix = f"{index:04d}" if index is not None else uuid4().hex[:8].upper()
        return f"{batch_id}-S{suffix}"

    def analyze_sample(
        self,
        sample_id: str,
        batch_id: str,
        image_path: str | Path,
        mask_dir: str | Path,
        drift_score: float = 0.0,
    ) -> dict:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image does not exist: {image_path}")
        mask_dir = ensure_directory(mask_dir)
        mask_path = mask_dir / f"{sample_id}_mask.png"

        segmentation_result = self.model_service.segmentation_model.predict_and_save(
            image=image_path,
            output_path=mask_path,
        )
        grading_result = self.model_service.grading_model.predict(
            image=image_path,
            mask=segmentation_result.mask,
        )
        review_result = self.review_service.evaluate(
            pred_grade=grading_result.pred_grade,
            pred_confidence=grading_result.pred_confidence,
            feature_delta_e=grading_result.feature_delta_e,
            feature_tc=grading_result.feature_tc,
            drift_score=drift_score,
            sample_id=sample_id,
        )

        record = {
            "sample_id": sample_id,
            "batch_id": batch_id,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "pred_grade": grading_result.pred_grade,
            "pred_confidence": grading_result.pred_confidence,
            "feature_rh": grading_result.feature_rh,
            "feature_delta_e": grading_result.feature_delta_e,
            "feature_tc": grading_result.feature_tc,
            "review_flag": review_result["review_flag"],
            "review_priority": review_result["review_priority"],
            "review_status": "WAITING_REVIEW" if review_result["review_flag"] else "AUTO_PASS",
            "task_status": "WAITING_REVIEW" if review_result["review_flag"] else "COMPLETED",
            "model_version_seg": segmentation_result.model_version,
            "model_version_cls": grading_result.model_version,
            "remark": review_result["review_reason"],
        }
        if self.sample_repository is not None:
            self.sample_repository.create(record)
        return record

    def analyze_folder(
        self,
        image_dir: str | Path,
        batch_id: str,
        mask_dir: str | Path,
        drift_score: float = 0.0,
        excluded_names: set[str] | None = None,
    ) -> list[dict]:
        records: list[dict] = []
        for index, image_path in enumerate(find_image_files(image_dir, excluded_names=excluded_names), start=1):
            sample_id = self.generate_sample_id(batch_id=batch_id, index=index)
            records.append(
                self.analyze_sample(
                    sample_id=sample_id,
                    batch_id=batch_id,
                    image_path=image_path,
                    mask_dir=mask_dir,
                    drift_score=drift_score,
                )
            )
        return records
