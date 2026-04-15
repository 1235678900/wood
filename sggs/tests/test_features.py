from __future__ import annotations

import numpy as np

from sggs.features.extractor import SegmentationFeatureExtractor


def test_feature_extraction_on_synthetic_mask():
    extractor = SegmentationFeatureExtractor(mask_threshold=1)

    image = np.zeros((20, 30, 3), dtype=np.uint8)
    image[..., 0] = 100
    image[..., 1] = 120
    image[..., 2] = 140

    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:15, 10:20] = 255

    result = extractor.extract(sample_id="S1", image_rgb=image, mask=mask)

    assert result.sample_id == "S1"
    assert len(result.feature_names) == len(result.feature_vector)
    assert result.feature_dict["target_area"] == 100
    assert 0 < result.feature_dict["area_ratio"] < 1
    assert result.feature_dict["num_components"] == 1
