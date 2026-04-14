from __future__ import annotations

from math import sin
from pathlib import Path

from PIL import Image, ImageDraw
import yaml


SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def ensure_directory(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def load_yaml_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def list_image_files(directory: str | Path) -> list[Path]:
    folder = Path(directory)
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def ensure_demo_images(directory: str | Path, count: int = 6) -> list[Path]:
    """Generate simple wooden-board demo images if the folder is empty."""
    folder = ensure_directory(directory)
    existing = list_image_files(folder)
    if existing:
        return existing

    width, height = 960, 280
    for index in range(1, count + 1):
        image = Image.new("RGB", (width, height), color=(188, 150, 110))
        draw = ImageDraw.Draw(image)

        for x in range(width):
            wave = int(12 * sin((x / 38.0) + index))
            grain = int(8 * sin((x / 17.0) + index * 0.6))
            base = 165 + wave + grain
            color = (
                max(90, min(220, base + 18)),
                max(70, min(200, base)),
                max(50, min(180, base - 22)),
            )
            draw.line((x, 0, x, height), fill=color)

        heart_left = 120 + index * 35
        heart_right = min(width - 80, heart_left + 300 + index * 20)
        draw.rounded_rectangle(
            (heart_left, 30, heart_right, height - 30),
            radius=36,
            fill=(120 + index * 6, 82 + index * 3, 50 + index * 2),
        )

        knot_x = 160 + index * 95
        knot_y = 80 + (index % 3) * 45
        draw.ellipse((knot_x, knot_y, knot_x + 46, knot_y + 46), fill=(92, 62, 42))
        draw.ellipse((knot_x + 120, knot_y + 30, knot_x + 154, knot_y + 64), fill=(100, 70, 46))

        image.save(folder / f"demo_board_{index:02d}.png")

    return list_image_files(folder)
