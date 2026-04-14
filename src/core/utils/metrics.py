from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


DEFAULT_HEARTWOOD_VALUES = (1, 255)
GRADE_RULE_BOUNDARIES = {
    "a": {"rh_min": 0.52, "delta_e_max": 10.8, "tc_max": 4.4},
    "c": {"rh_max": 0.36, "delta_e_min": 14.2, "tc_min": 6.0},
}


@dataclass(slots=True)
class FeatureBundle:
    heartwood_ratio: float
    delta_e_star: float
    texture_contrast: float
    glcm_contrast: float
    glcm_homogeneity: float
    glcm_energy: float
    color_variance: float
    defect_ratio: float
    edge_roughness: float


def _as_2d_mask(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Mask must be 2D or 3D array, got shape={array.shape}")
    return array


def _resolve_heartwood_mask(
    mask: np.ndarray,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
) -> np.ndarray:
    mask_2d = _as_2d_mask(mask)
    values = tuple(int(value) for value in heartwood_values)
    if values:
        heartwood = np.isin(mask_2d, values)
        if heartwood.any():
            return heartwood
    return mask_2d > 0


def compute_heartwood_ratio(
    mask: np.ndarray,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
) -> float:
    mask_2d = _as_2d_mask(mask)
    total = mask_2d.size
    if total == 0:
        return 0.0
    return float(np.count_nonzero(_resolve_heartwood_mask(mask, heartwood_values)) / total)


def _rgb_to_lab(image_rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(image_rgb, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"RGB image must have shape (H,W,3), got {image.shape}")

    rgb = image / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ matrix.T
    white = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    xyz_scaled = xyz / white

    eps = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    f_xyz = np.where(xyz_scaled > eps, np.cbrt(xyz_scaled), (kappa * xyz_scaled + 16.0) / 116.0)

    l = 116.0 * f_xyz[..., 1] - 16.0
    a = 500.0 * (f_xyz[..., 0] - f_xyz[..., 1])
    b = 200.0 * (f_xyz[..., 1] - f_xyz[..., 2])
    return np.stack([l, a, b], axis=-1)


def compute_delta_e_star(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
) -> float:
    image = np.asarray(image_rgb)
    heartwood = _resolve_heartwood_mask(mask, heartwood_values)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Image must have shape (H,W,3), got {image.shape}")
    if heartwood.shape != image.shape[:2]:
        raise ValueError("Mask and image size mismatch")

    non_heartwood = ~heartwood
    if not heartwood.any() or not non_heartwood.any():
        return 0.0

    lab = _rgb_to_lab(image)
    hw_mean = lab[heartwood].mean(axis=0)
    sw_mean = lab[non_heartwood].mean(axis=0)
    return float(np.linalg.norm(hw_mean - sw_mean))


def compute_texture_contrast(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
) -> float:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Image must have shape (H,W,3), got {image.shape}")

    gray = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    values = gray.ravel()
    if mask is not None:
        region = _resolve_heartwood_mask(mask, heartwood_values)
        if region.shape != gray.shape:
            raise ValueError("Mask and image size mismatch")
        values = gray[region]

    if values.size <= 1:
        return 0.0
    values = values.astype(np.float64) / 255.0
    return float(np.std(values, ddof=0))


def compute_glcm_multidirectional(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
    levels: int = 16,
) -> tuple[float, float, float]:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Image must have shape (H,W,3), got {image.shape}")
    if levels < 2:
        raise ValueError("levels must be >= 2")

    gray = (0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]).astype(np.float64)
    quant = np.clip((gray / 256.0 * levels).astype(np.int32), 0, levels - 1)

    if mask is not None:
        region = _resolve_heartwood_mask(mask, heartwood_values)
        if region.shape != quant.shape:
            raise ValueError("Mask and image size mismatch")
    else:
        region = np.ones_like(quant, dtype=bool)

    offsets = ((0, 1), (-1, 1), (-1, 0), (-1, -1))
    i_idx = np.arange(levels, dtype=np.float64)[:, None]
    j_idx = np.arange(levels, dtype=np.float64)[None, :]
    diff2 = (i_idx - j_idx) ** 2
    contrasts: list[float] = []
    homogeneities: list[float] = []
    energies: list[float] = []

    for dy, dx in offsets:
        y0 = max(0, -dy)
        y1 = min(quant.shape[0], quant.shape[0] - dy)
        x0 = max(0, -dx)
        x1 = min(quant.shape[1], quant.shape[1] - dx)
        if y0 >= y1 or x0 >= x1:
            continue

        a = quant[y0:y1, x0:x1]
        b = quant[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        active = region[y0:y1, x0:x1] & region[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        if not np.any(active):
            continue

        ii = a[active].astype(np.int64)
        jj = b[active].astype(np.int64)
        glcm = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(glcm, (ii, jj), 1.0)
        np.add.at(glcm, (jj, ii), 1.0)
        total = glcm.sum()
        if total <= 0:
            continue

        p = glcm / total
        contrasts.append(float(np.sum(diff2 * p)))
        homogeneities.append(float(np.sum(p / (1.0 + diff2))))
        energies.append(float(np.sum(p * p)))

    if not contrasts:
        return 0.0, 0.0, 0.0
    return float(np.mean(contrasts)), float(np.mean(homogeneities)), float(np.mean(energies))


def compute_color_variance_feature(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
) -> float:
    image = np.asarray(image_rgb)
    heartwood = _resolve_heartwood_mask(mask, heartwood_values)
    if heartwood.shape != image.shape[:2]:
        raise ValueError("Mask and image size mismatch")
    sapwood = ~heartwood
    lab = _rgb_to_lab(image)

    def _dispersion(values: np.ndarray) -> float:
        if values.shape[0] <= 1:
            return 0.0
        center = values.mean(axis=0, keepdims=True)
        distances = np.linalg.norm(values - center, axis=1)
        return float(np.var(distances))

    hw_disp = _dispersion(lab[heartwood]) if np.any(heartwood) else 0.0
    sw_disp = _dispersion(lab[sapwood]) if np.any(sapwood) else 0.0
    return float((hw_disp + sw_disp) / 2.0)


def compute_defect_ratio(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
    z_threshold: float = 2.0,
) -> float:
    image = np.asarray(image_rgb)
    gray = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    values = gray.ravel().astype(np.float64)
    if mask is not None:
        region = _resolve_heartwood_mask(mask, heartwood_values)
        values = gray[region].astype(np.float64)
    if values.size <= 2:
        return 0.0

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_sigma = 1.4826 * mad if mad > 1e-8 else float(np.std(values))
    if robust_sigma <= 1e-8:
        return 0.0
    anomaly = np.abs(values - median) > (z_threshold * robust_sigma)
    return float(np.mean(anomaly))


def compute_edge_roughness(
    mask: np.ndarray,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
) -> float:
    region = _resolve_heartwood_mask(mask, heartwood_values)
    area = int(np.count_nonzero(region))
    if area == 0:
        return 0.0
    padded = np.pad(region.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    dh = np.abs(np.diff(padded, axis=0))
    dw = np.abs(np.diff(padded, axis=1))
    perimeter = float(np.sum(dh) + np.sum(dw))
    if perimeter <= 0:
        return 0.0
    return float((perimeter * perimeter) / (4.0 * np.pi * area))


def extract_feature_bundle(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    heartwood_values: Iterable[int] = DEFAULT_HEARTWOOD_VALUES,
    texture_scale: float = 25.0,
) -> FeatureBundle:
    """Extract the key grading features plus several auxiliary descriptors."""
    glcm_contrast, glcm_homogeneity, glcm_energy = compute_glcm_multidirectional(
        image_rgb,
        mask,
        heartwood_values=heartwood_values,
    )
    return FeatureBundle(
        heartwood_ratio=compute_heartwood_ratio(mask, heartwood_values=heartwood_values),
        delta_e_star=compute_delta_e_star(image_rgb, mask, heartwood_values=heartwood_values),
        texture_contrast=compute_texture_contrast(image_rgb, mask, heartwood_values=heartwood_values) * texture_scale,
        glcm_contrast=glcm_contrast,
        glcm_homogeneity=glcm_homogeneity,
        glcm_energy=glcm_energy,
        color_variance=compute_color_variance_feature(image_rgb, mask, heartwood_values=heartwood_values),
        defect_ratio=compute_defect_ratio(image_rgb, mask, heartwood_values=heartwood_values),
        edge_roughness=compute_edge_roughness(mask, heartwood_values=heartwood_values),
    )


def calculate_batch_drift_score(
    batch_means: dict[str, float],
    reference_means: dict[str, float],
    reference_stds: dict[str, float],
    weights: dict[str, float] | None = None,
    epsilon: float = 1e-6,
) -> float:
    """Compute simplified drift score using standardized feature distances."""
    active_weights = weights or {"rh": 0.4, "delta_e": 0.3, "tc": 0.3}
    score = 0.0
    for feature, weight in active_weights.items():
        batch_value = float(batch_means.get(feature, 0.0))
        reference_value = float(reference_means.get(feature, 0.0))
        std = float(reference_stds.get(feature, 1.0))
        score += weight * abs(batch_value - reference_value) / (std + epsilon)
    return float(score)
