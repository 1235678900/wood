from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage import measure


@dataclass(slots=True)
class FeatureResult:
    """Container for deterministic feature output."""

    sample_id: str
    feature_dict: dict[str, float]
    feature_names: list[str]
    feature_vector: np.ndarray


class SegmentationFeatureExtractor:
    """Extract structured grading features from image + segmentation mask."""

    def __init__(self, mask_threshold: int = 1):
        self.mask_threshold = mask_threshold
        self.feature_names = self._feature_names()

    @staticmethod
    def _feature_names() -> list[str]:
        names = [
            # geometric
            "target_area",
            "area_ratio",
            "perimeter",
            "compactness",
            "bbox_width",
            "bbox_height",
            "bbox_aspect_ratio",
            "convex_hull_area",
            "solidity",
            "extent",
            # topology
            "num_components",
            "largest_component_ratio",
            "hole_count",
            "euler_number",
            # boundary
            "boundary_length",
            "boundary_complexity",
            "contour_roughness",
            "shape_irregularity",
            # color / stats
            "mean_r",
            "mean_g",
            "mean_b",
            "std_r",
            "std_g",
            "std_b",
            "mean_h",
            "mean_s",
            "mean_v",
            "std_h",
            "std_s",
            "std_v",
            "gray_mean",
            "gray_std",
            "lab_mean_l",
            "lab_mean_a",
            "lab_mean_b",
            "lab_std_l",
            "lab_std_a",
            "lab_std_b",
            # spatial
            "centroid_x_norm",
            "centroid_y_norm",
            "horizontal_occupancy_ratio",
            "vertical_occupancy_ratio",
            "region_spread_width",
            "region_spread_height",
        ]
        return names

    def extract_from_paths(self, sample_id: str, image_path: str | Path, mask_path: str | Path) -> FeatureResult:
        """Load files and extract features."""
        image = self._read_image(image_path)
        mask = self._read_mask(mask_path)
        return self.extract(sample_id=sample_id, image_rgb=image, mask=mask)

    def extract(self, sample_id: str, image_rgb: np.ndarray, mask: np.ndarray) -> FeatureResult:
        """Extract deterministic feature dict and vector."""
        binary = self._to_binary_mask(mask)
        h, w = binary.shape
        img_area = float(h * w)
        target_area = float(np.count_nonzero(binary))
        area_ratio = target_area / img_area if img_area > 0 else 0.0

        perimeter = float(measure.perimeter(binary, neighborhood=8)) if target_area > 0 else 0.0
        compactness = float((4.0 * np.pi * target_area) / (perimeter**2)) if perimeter > 1e-8 else 0.0

        bbox_x, bbox_y, bbox_w, bbox_h = self._bbox(binary)
        bbox_area = float(bbox_w * bbox_h)
        bbox_aspect_ratio = float(bbox_w / bbox_h) if bbox_h > 0 else 0.0

        contour = self._largest_contour(binary)
        hull_area, hull_perimeter = self._convex_hull_metrics(contour)
        solidity = float(target_area / hull_area) if hull_area > 1e-8 else 0.0
        extent = float(target_area / bbox_area) if bbox_area > 1e-8 else 0.0

        num_components, largest_component_ratio = self._component_features(binary, target_area)
        euler_number = float(measure.euler_number(binary.astype(np.uint8), connectivity=1)) if target_area > 0 else 0.0
        hole_count = float(max(int(num_components - euler_number), 0))

        boundary_length = perimeter
        boundary_complexity = float(perimeter / (2.0 * np.sqrt(np.pi * target_area))) if target_area > 1e-8 else 0.0
        contour_roughness = float(perimeter / hull_perimeter) if hull_perimeter > 1e-8 else 0.0
        shape_irregularity = float(max(0.0, 1.0 - compactness))

        color_stats = self._color_features(image_rgb, binary)

        centroid_x_norm, centroid_y_norm = self._centroid(binary, w, h)
        horizontal_occupancy_ratio = self._horizontal_occupancy(binary)
        vertical_occupancy_ratio = self._vertical_occupancy(binary)
        region_spread_width = float(bbox_w / w) if w > 0 else 0.0
        region_spread_height = float(bbox_h / h) if h > 0 else 0.0

        feature_dict: dict[str, float] = {
            "target_area": target_area,
            "area_ratio": area_ratio,
            "perimeter": perimeter,
            "compactness": compactness,
            "bbox_width": float(bbox_w),
            "bbox_height": float(bbox_h),
            "bbox_aspect_ratio": bbox_aspect_ratio,
            "convex_hull_area": hull_area,
            "solidity": solidity,
            "extent": extent,
            "num_components": float(num_components),
            "largest_component_ratio": largest_component_ratio,
            "hole_count": hole_count,
            "euler_number": euler_number,
            "boundary_length": boundary_length,
            "boundary_complexity": boundary_complexity,
            "contour_roughness": contour_roughness,
            "shape_irregularity": shape_irregularity,
            **color_stats,
            "centroid_x_norm": centroid_x_norm,
            "centroid_y_norm": centroid_y_norm,
            "horizontal_occupancy_ratio": horizontal_occupancy_ratio,
            "vertical_occupancy_ratio": vertical_occupancy_ratio,
            "region_spread_width": region_spread_width,
            "region_spread_height": region_spread_height,
        }

        vector = np.array([feature_dict[k] for k in self.feature_names], dtype=np.float64)
        return FeatureResult(
            sample_id=sample_id,
            feature_dict=feature_dict,
            feature_names=self.feature_names,
            feature_vector=vector,
        )

    @staticmethod
    def _read_image(path: str | Path) -> np.ndarray:
        p = Path(path)
        image = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {p}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _read_mask(path: str | Path) -> np.ndarray:
        p = Path(path)
        mask = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Unable to read mask: {p}")
        return mask

    def _to_binary_mask(self, mask: np.ndarray) -> np.ndarray:
        arr = mask
        if arr.ndim == 3:
            arr = arr[..., 0]
        return (arr >= self.mask_threshold).astype(np.uint8)

    @staticmethod
    def _bbox(binary: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(binary > 0)
        if len(xs) == 0:
            return 0, 0, 0, 0
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return x0, y0, x1 - x0 + 1, y1 - y0 + 1

    @staticmethod
    def _largest_contour(binary: np.ndarray) -> np.ndarray | None:
        contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    @staticmethod
    def _convex_hull_metrics(contour: np.ndarray | None) -> tuple[float, float]:
        if contour is None or len(contour) < 3:
            return 0.0, 0.0
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        hull_perimeter = float(cv2.arcLength(hull, closed=True))
        return hull_area, hull_perimeter

    @staticmethod
    def _component_features(binary: np.ndarray, target_area: float) -> tuple[int, float]:
        if target_area <= 0:
            return 0, 0.0
        num_labels, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
        component_sizes = [int(np.sum(labels == idx)) for idx in range(1, num_labels)]
        if not component_sizes:
            return 0, 0.0
        largest = max(component_sizes)
        return len(component_sizes), float(largest / target_area)

    @staticmethod
    def _region_stats(arr: np.ndarray, mask_bool: np.ndarray) -> tuple[float, float]:
        values = arr[mask_bool]
        if values.size == 0:
            return 0.0, 0.0
        return float(values.mean()), float(values.std(ddof=0))

    def _color_features(self, image_rgb: np.ndarray, binary: np.ndarray) -> dict[str, float]:
        mask_bool = binary.astype(bool)
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)

        out: dict[str, float] = {}

        for idx, channel_name in enumerate(("r", "g", "b")):
            mean, std = self._region_stats(image_rgb[..., idx], mask_bool)
            out[f"mean_{channel_name}"] = mean
            out[f"std_{channel_name}"] = std

        for idx, channel_name in enumerate(("h", "s", "v")):
            mean, std = self._region_stats(hsv[..., idx], mask_bool)
            out[f"mean_{channel_name}"] = mean
            out[f"std_{channel_name}"] = std

        gray_mean, gray_std = self._region_stats(gray, mask_bool)
        out["gray_mean"] = gray_mean
        out["gray_std"] = gray_std

        for idx, channel_name in enumerate(("l", "a", "b")):
            mean, std = self._region_stats(lab[..., idx], mask_bool)
            out[f"lab_mean_{channel_name}"] = mean
            out[f"lab_std_{channel_name}"] = std

        return out

    @staticmethod
    def _centroid(binary: np.ndarray, width: int, height: int) -> tuple[float, float]:
        if np.count_nonzero(binary) == 0:
            return 0.0, 0.0
        ys, xs = np.where(binary > 0)
        cx = float(xs.mean() / max(width - 1, 1))
        cy = float(ys.mean() / max(height - 1, 1))
        return cx, cy

    @staticmethod
    def _horizontal_occupancy(binary: np.ndarray) -> float:
        if binary.shape[1] == 0:
            return 0.0
        occupied_cols = np.any(binary > 0, axis=0).sum()
        return float(occupied_cols / binary.shape[1])

    @staticmethod
    def _vertical_occupancy(binary: np.ndarray) -> float:
        if binary.shape[0] == 0:
            return 0.0
        occupied_rows = np.any(binary > 0, axis=1).sum()
        return float(occupied_rows / binary.shape[0])


def feature_result_to_row(result: FeatureResult, label: str, split: str, image_path: str, mask_path: str) -> dict[str, Any]:
    """Convert feature result to a serializable tabular row."""
    row: dict[str, Any] = {
        "sample_id": result.sample_id,
        "label": label,
        "split": split,
        "image_path": image_path,
        "mask_path": mask_path,
    }
    row.update(result.feature_dict)
    return row
