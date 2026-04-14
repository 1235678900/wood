from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from src.core.utils.file_utils import ensure_directory

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(image: str | Path) -> np.ndarray:
    """Read an image file as RGB numpy array."""
    return np.array(Image.open(image).convert("RGB"), dtype=np.uint8)


def read_mask_image(mask: str | Path) -> np.ndarray:
    """Read a segmentation mask as a single-channel uint8 image."""
    return np.array(Image.open(mask).convert("L"), dtype=np.uint8)


def align_mask_to_image(mask: np.ndarray, image_shape: tuple[int, int] | tuple[int, int, int]) -> np.ndarray:
    """Resize or transpose mask so it matches the source image shape."""
    target_h, target_w = image_shape[:2]
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]

    if array.shape == (target_h, target_w):
        return array.astype(np.uint8)

    if array.shape == (target_w, target_h):
        array = array.T
        if array.shape == (target_h, target_w):
            return array.astype(np.uint8)

    resized = Image.fromarray(array).resize((target_w, target_h), resample=Image.Resampling.NEAREST)
    return np.array(resized, dtype=np.uint8)


def find_image_files(directory: str | Path, excluded_names: set[str] | None = None) -> list[Path]:
    """Discover supported image files in a folder, optionally filtering exclusions."""
    folder = Path(directory)
    if not folder.exists():
        raise FileNotFoundError(f"Image directory does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Image path is not a directory: {folder}")

    blocked = excluded_names or set()
    files = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.name not in blocked
    ]
    return sorted(files, key=lambda path: path.name.lower())


def find_mask_for_image(image_path: str | Path, masks_dir: str | Path, mask_suffix: str = "_mask") -> Path | None:
    """Find a mask file for an image using either stem+suffix or plain stem matching."""
    image_path = Path(image_path)
    masks_dir = Path(masks_dir)
    candidates: list[Path] = []
    for extension in sorted(IMAGE_EXTENSIONS):
        candidates.append(masks_dir / f"{image_path.stem}{mask_suffix}{extension}")
    for extension in sorted(IMAGE_EXTENSIONS):
        candidates.append(masks_dir / f"{image_path.stem}{extension}")

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def find_image_mask_pairs(
    images_dir: str | Path,
    masks_dir: str | Path,
    mask_suffix: str = "_mask",
    excluded_names: set[str] | None = None,
) -> list[tuple[Path, Path]]:
    """Pair images with masks using conventional mask naming rules."""
    pairs: list[tuple[Path, Path]] = []
    for image_path in find_image_files(images_dir, excluded_names=excluded_names):
        mask_path = find_mask_for_image(image_path=image_path, masks_dir=masks_dir, mask_suffix=mask_suffix)
        if mask_path is not None:
            pairs.append((image_path, mask_path))
    return pairs


def save_mask_image(mask: np.ndarray, output_path: str | Path) -> None:
    """Save a uint8 mask to disk."""
    target = Path(output_path)
    ensure_directory(target.parent)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(target)


def create_mask_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Overlay a red segmentation mask on top of the source image."""
    mask_bool = align_mask_to_image(mask, image.shape) > 127
    overlay = image.copy().astype(np.float32)
    overlay[mask_bool] = overlay[mask_bool] * (1 - alpha) + np.array([255, 60, 60], dtype=np.float32) * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def numpy_to_qpixmap(image: np.ndarray):
    """Convert numpy image to QPixmap lazily to avoid PySide6 import during tests."""
    from PySide6.QtGui import QImage, QPixmap

    array = np.ascontiguousarray(image)
    if array.ndim == 2:
        qimage = QImage(array.data, array.shape[1], array.shape[0], array.strides[0], QImage.Format_Grayscale8)
        return QPixmap.fromImage(qimage.copy())

    qimage = QImage(array.data, array.shape[1], array.shape[0], array.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())
