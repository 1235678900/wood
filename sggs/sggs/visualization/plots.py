from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str | Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Return RGB overlay image."""
    out = image_rgb.copy().astype(np.float32)
    red = np.zeros_like(out)
    red[..., 0] = 255
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * red[m]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_contour(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw contour on RGB image."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = image_rgb.copy()
    cv2.drawContours(out, contours, -1, (0, 255, 0), 2)
    return out


def save_sample_visualization(
    image_path: str | Path,
    mask_path: str | Path,
    feature_summary: dict[str, float],
    out_path: str | Path,
) -> Path:
    """Save one qualitative panel: original/overlay/contour + feature text."""
    img = read_rgb(image_path)
    mask = read_mask(mask_path)
    overlay = overlay_mask(img, mask)
    contour = draw_contour(img, mask)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title("Image")

    plt.subplot(1, 3, 2)
    plt.imshow(overlay)
    plt.axis("off")
    plt.title("Mask Overlay")

    plt.subplot(1, 3, 3)
    plt.imshow(contour)
    plt.axis("off")
    lines = [f"{k}: {v:.4f}" for k, v in list(feature_summary.items())[:8]]
    plt.title("Contour + Features")
    plt.xlabel("\n".join(lines), fontsize=8)

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def save_retrieval_grid(
    query_image: str | Path,
    query_mask: str | Path,
    neighbor_rows: list[dict],
    out_path: str | Path,
) -> Path:
    """Save query + retrieved neighbor visualization grid."""
    rows = 1 + len(neighbor_rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 3 * rows))

    qimg = read_rgb(query_image)
    qmask = read_mask(query_mask)
    plt.subplot(rows, 2, 1)
    plt.imshow(qimg)
    plt.title("Query Image")
    plt.axis("off")
    plt.subplot(rows, 2, 2)
    plt.imshow(overlay_mask(qimg, qmask))
    plt.title("Query Overlay")
    plt.axis("off")

    for i, n in enumerate(neighbor_rows, start=1):
        img = read_rgb(n["image_path"])
        mask = read_mask(n["mask_path"])
        plt.subplot(rows, 2, i * 2 + 1)
        plt.imshow(img)
        plt.title(f"Neighbor {i}: {n.get('sample_id')} ({n.get('label')})")
        plt.axis("off")

        plt.subplot(rows, 2, i * 2 + 2)
        plt.imshow(overlay_mask(img, mask))
        plt.title(f"Score: {n.get('score', 0):.4f}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out
