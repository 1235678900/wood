from __future__ import annotations

from pathlib import Path

import pandas as pd

from sggs.features.extractor import SegmentationFeatureExtractor, feature_result_to_row
from sggs.utils.logging_utils import setup_logger


def extract_features_dataframe(
    metadata_df: pd.DataFrame,
    extractor: SegmentationFeatureExtractor,
    logger_name: str = "sggs.features.batch",
) -> pd.DataFrame:
    """Batch extract features for metadata dataframe."""
    logger = setup_logger(name=logger_name)
    rows: list[dict] = []

    for row in metadata_df.itertuples(index=False):
        result = extractor.extract_from_paths(
            sample_id=str(row.sample_id),
            image_path=Path(row.image_path),
            mask_path=Path(row.mask_path),
        )
        rows.append(
            feature_result_to_row(
                result=result,
                label=str(row.label),
                split=str(row.split),
                image_path=str(row.image_path),
                mask_path=str(row.mask_path),
            )
        )

    logger.info("Extracted features for %d samples", len(rows))
    return pd.DataFrame(rows)
