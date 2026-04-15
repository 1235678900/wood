#!/usr/bin/env python3
"""Generate synthetic wood images and masks for all 761 samples in labels.csv.

Each sample gets a 256×256 RGB image (light sapwood background + dark heartwood
region) and a binary PNG mask, with visual properties calibrated per grade:

  Grade A  high area_ratio (~0.65), compact single region, dark reddish-brown HW
  Grade B  medium area_ratio (~0.42), moderate, medium-brown HW
  Grade C  low area_ratio (~0.13), fragmented (2-6 blobs), light HW

After generating images/masks the script re-runs prepare_labels.py so that
data/sggs_metadata.csv is updated with correct Linux paths for all 761 samples.

Usage
-----
    python scripts/generate_synthetic_data.py

Outputs
-------
    data/showcase_images/<sample_id>.jpg   (761 RGB images, 256×256)
    data/showcase_masks/<sample_id>.png    (761 binary masks, 256×256)
    data/sggs_metadata.csv                 (761 rows, Linux absolute paths)
    data/sggs_metadata_report.json         (updated validation report)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Grade configuration
# Each entry: area_ratio=(min,max,mean,std), n_components=(min,max),
#             heartwood_rgb=([r_lo,g_lo,b_lo],[r_hi,g_hi,b_hi]),
#             sapwood_rgb=([r_lo,g_lo,b_lo],[r_hi,g_hi,b_hi])
# ---------------------------------------------------------------------------
GRADE_CFG: dict[str, dict] = {
    # Intentional overlap between adjacent grades so classifiers face realistic
    # difficulty (boundary A-B and B-C cases) rather than perfectly clean splits.
    "A": dict(
        area_ratio=(0.38, 0.88, 0.63, 0.11),   # wider std → overlap with B
        n_components=(1, 2),
        heartwood_rgb=([105, 70, 46], [138, 100, 72]),
        sapwood_rgb=([183, 155, 118], [212, 185, 148]),
    ),
    "B": dict(
        area_ratio=(0.22, 0.68, 0.44, 0.11),   # overlaps with both A and C
        n_components=(1, 4),
        heartwood_rgb=([132, 98, 68], [170, 136, 102]),
        sapwood_rgb=([183, 155, 118], [212, 185, 148]),
    ),
    "C": dict(
        area_ratio=(0.04, 0.35, 0.17, 0.08),   # wider upper tail → overlap with B
        n_components=(2, 7),
        heartwood_rgb=([155, 128, 98], [192, 165, 135]),
        sapwood_rgb=([183, 155, 118], [212, 185, 148]),
    ),
}

IMG_H, IMG_W = 256, 256


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_color(lo: list[int], hi: list[int], rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.integers(lo[c], hi[c] + 1) for c in range(3)], dtype=np.uint8)


def _draw_ellipse_mask(mask: np.ndarray, cx: float, cy: float,
                       rx: float, ry: float, angle: float) -> None:
    """Draw a filled ellipse onto *mask* in-place."""
    center = (max(0, min(IMG_W - 1, int(round(cx)))),
              max(0, min(IMG_H - 1, int(round(cy)))))
    axes = (max(1, int(round(rx))), max(1, int(round(ry))))
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)


def _make_mask(label: str, rng: np.random.Generator) -> np.ndarray:
    """Generate a binary mask with grade-appropriate shape properties."""
    cfg = GRADE_CFG[label]
    ar_min, ar_max, ar_mean, ar_std = cfg["area_ratio"]
    target_ar = float(np.clip(rng.normal(ar_mean, ar_std), ar_min, ar_max))

    n_min, n_max = cfg["n_components"]
    n_comp = int(rng.integers(n_min, n_max + 1))

    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    total_pixels = IMG_H * IMG_W

    for _ in range(n_comp):
        # Area for this component (±20 % random variation, cap at 40 % of image)
        comp_ar = min(target_ar / n_comp * float(rng.uniform(0.75, 1.25)), 0.40)
        comp_pixels = comp_ar * total_pixels

        # Random aspect ratio 0.5-2.0; derive semi-axes from area
        aspect = float(rng.uniform(0.5, 2.0))      # rx / ry
        ry = float(np.sqrt(comp_pixels / (np.pi * aspect)))
        rx = ry * aspect

        # Clamp to ≤ 47 % of each dimension so ellipse fits inside image
        rx = min(rx, IMG_W * 0.47)
        ry = min(ry, IMG_H * 0.47)

        # Random center (keep ellipse fully inside image)
        cx_lo, cx_hi = rx + 1, IMG_W - rx - 1
        cy_lo, cy_hi = ry + 1, IMG_H - ry - 1

        cx = float(rng.uniform(cx_lo, cx_hi) if cx_lo < cx_hi else IMG_W / 2)
        cy = float(rng.uniform(cy_lo, cy_hi) if cy_lo < cy_hi else IMG_H / 2)

        angle = float(rng.uniform(0, 180))
        _draw_ellipse_mask(mask, cx, cy, rx, ry, angle)

    # Slight morphological roughening for B and C grades
    if label in ("B", "C"):
        ksz = 5 if label == "C" else 3
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        # Tiny random holes / bumps
        noise = (rng.random((IMG_H, IMG_W)) < 0.015).astype(np.uint8) * 255
        mask = cv2.bitwise_or(mask, noise)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def _make_image(mask: np.ndarray, label: str, rng: np.random.Generator) -> np.ndarray:
    """Generate a wood-like RGB image from a binary mask."""
    cfg = GRADE_CFG[label]
    hw_color = _rand_color(cfg["heartwood_rgb"][0], cfg["heartwood_rgb"][1], rng)
    sw_color = _rand_color(cfg["sapwood_rgb"][0], cfg["sapwood_rgb"][1], rng)

    image = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)

    # Fill entire image with sapwood colour + per-pixel Gaussian noise
    for c in range(3):
        base = np.full((IMG_H, IMG_W), float(sw_color[c]), dtype=np.float32)
        base += rng.normal(0.0, 7.0, (IMG_H, IMG_W)).astype(np.float32)
        image[..., c] = base

    # Overlay heartwood colour on masked region
    hw_bool = mask.astype(bool)
    for c in range(3):
        channel = np.full((IMG_H, IMG_W), float(hw_color[c]), dtype=np.float32)
        channel += rng.normal(0.0, 9.0, (IMG_H, IMG_W)).astype(np.float32)
        image[..., c][hw_bool] = channel[hw_bool]

    # Add horizontal wood-grain lines (slightly darker bands)
    y = 0
    while y < IMG_H:
        grain_h = int(rng.integers(1, 4))
        darkness = float(rng.integers(-18, -4))
        image[y:y + grain_h] = np.clip(image[y:y + grain_h] + darkness, 0, 255)
        y += grain_h + int(rng.integers(4, 14))

    return np.clip(image, 0, 255).astype(np.uint8)


def generate_sample(sample_id: str, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (image_rgb, mask) for one sample, seeded deterministically."""
    seed = abs(hash(sample_id)) % (2**31 - 1)
    rng = np.random.default_rng(seed)
    mask = _make_mask(label, rng)
    image = _make_image(mask, label, rng)
    return image, mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    labels_csv = PROJECT_ROOT / "labels.csv"
    img_dir = PROJECT_ROOT / "data" / "showcase_images"
    mask_dir = PROJECT_ROOT / "data" / "showcase_masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labels_csv)
    df.columns = [c.lower().strip() for c in df.columns]

    # Detect column names
    img_col = next(
        (c for c in df.columns if any(k in c for k in ("image", "file", "name"))),
        df.columns[0],
    )
    lbl_col = next(
        (c for c in df.columns if any(k in c for k in ("label", "grade", "class"))),
        df.columns[1],
    )

    print(f"Found {len(df)} rows in {labels_csv}")
    print(f"Image column: '{img_col}', Label column: '{lbl_col}'")
    print(f"Label distribution: {df[lbl_col].value_counts().to_dict()}")

    skipped = 0
    for i, row in df.iterrows():
        raw_name = str(row[img_col]).strip()
        label = str(row[lbl_col]).strip()
        sample_id = Path(raw_name).stem

        if label not in GRADE_CFG:
            print(f"  [SKIP] {sample_id}: unknown label '{label}'")
            skipped += 1
            continue

        image_rgb, mask = generate_sample(sample_id, label)

        img_path = img_dir / f"{sample_id}.jpg"
        mask_path = mask_dir / f"{sample_id}.png"

        # Save image as BGR (OpenCV convention)
        cv2.imwrite(str(img_path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_path), mask)

        if (i + 1) % 100 == 0:
            print(f"  Generated {i + 1}/{len(df)} samples...")

    print(f"\nGenerated {len(df) - skipped} images → {img_dir}")
    print(f"Generated {len(df) - skipped} masks  → {mask_dir}")

    # Re-run prepare_labels.py to update sggs_metadata.csv with Linux paths
    prepare_script = PROJECT_ROOT / "scripts" / "prepare_labels.py"
    print(f"\nRegenerating data/sggs_metadata.csv via {prepare_script.name} ...")
    result = subprocess.run(
        [
            sys.executable,
            str(prepare_script),
            "--input", str(labels_csv),
            "--image-dir", str(img_dir),
            "--mask-dir", str(mask_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    if result.returncode != 0:
        print("STDERR:\n", result.stderr)
        raise RuntimeError("prepare_labels.py failed")
    print(result.stdout)
    print("Done — data/sggs_metadata.csv is ready.")


if __name__ == "__main__":
    main()
