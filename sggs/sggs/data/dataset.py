from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_COLUMNS_SINGLE = {"sample_id", "image_path", "mask_path", "split", "label"}
REQUIRED_COLUMNS_SPLIT = {"sample_id", "image_path", "mask_path", "label"}


class DatasetError(RuntimeError):
    """Raised when dataset files are malformed."""


@dataclass(slots=True)
class SampleRecord:
    sample_id: str
    image_path: Path
    mask_path: Path
    split: str
    label: str


class DatasetLoader:
    """Load SGGS datasets from folder splits or single metadata CSV."""

    def __init__(self, dataset_root: str | Path, metadata_csv: str | Path | None = None):
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.metadata_csv = Path(metadata_csv).expanduser().resolve() if metadata_csv else None

    def load_metadata(self, splits: Iterable[str] | None = None) -> pd.DataFrame:
        """Load metadata and resolve absolute image/mask paths."""
        if self.metadata_csv and self.metadata_csv.exists():
            df = self._load_from_single_csv(self.metadata_csv)
        else:
            df = self._load_from_split_folders()

        if splits is not None:
            split_set = set(splits)
            df = df[df["split"].isin(split_set)].reset_index(drop=True)

        self._validate_resolved_paths(df)
        return df

    def _load_from_single_csv(self, csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        missing = REQUIRED_COLUMNS_SINGLE - set(df.columns)
        if missing:
            raise DatasetError(f"Missing required columns in metadata csv {csv_path}: {sorted(missing)}")

        df = df.copy()
        df["image_path"] = df["image_path"].apply(lambda p: self._resolve_path(p, csv_path.parent))
        df["mask_path"] = df["mask_path"].apply(lambda p: self._resolve_path(p, csv_path.parent))
        return df

    def _load_from_split_folders(self) -> pd.DataFrame:
        if not self.dataset_root.exists():
            raise DatasetError(f"Dataset root does not exist: {self.dataset_root}")

        frames: list[pd.DataFrame] = []
        for split_dir in sorted(p for p in self.dataset_root.iterdir() if p.is_dir()):
            labels_path = split_dir / "labels.csv"
            if not labels_path.exists():
                continue
            split_name = split_dir.name

            frame = pd.read_csv(labels_path)
            missing = REQUIRED_COLUMNS_SPLIT - set(frame.columns)
            if missing:
                raise DatasetError(f"Missing required columns in {labels_path}: {sorted(missing)}")

            frame = frame.copy()
            frame["split"] = split_name
            frame["image_path"] = frame["image_path"].apply(lambda p: self._resolve_path(p, split_dir))
            frame["mask_path"] = frame["mask_path"].apply(lambda p: self._resolve_path(p, split_dir))
            frames.append(frame)

        if not frames:
            raise DatasetError(
                "No split labels.csv found. Expected dataset/<split>/labels.csv "
                "or provide metadata_csv with split column."
            )

        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _resolve_path(path_value: str, base_dir: Path) -> str:
        p = Path(path_value)
        if p.is_absolute():
            return str(p)
        return str((base_dir / p).resolve())

    @staticmethod
    def _validate_resolved_paths(df: pd.DataFrame) -> None:
        if df.empty:
            raise DatasetError("Loaded metadata is empty")

        missing_images = [p for p in df["image_path"] if not Path(p).exists()]
        missing_masks = [p for p in df["mask_path"] if not Path(p).exists()]

        if missing_images or missing_masks:
            snippets = []
            if missing_images:
                snippets.append(f"missing images: {missing_images[:3]}")
            if missing_masks:
                snippets.append(f"missing masks: {missing_masks[:3]}")
            raise DatasetError("; ".join(snippets))


def records_from_dataframe(df: pd.DataFrame) -> list[SampleRecord]:
    """Convert metadata dataframe to typed records."""
    return [
        SampleRecord(
            sample_id=str(row.sample_id),
            image_path=Path(row.image_path),
            mask_path=Path(row.mask_path),
            split=str(row.split),
            label=str(row.label),
        )
        for row in df.itertuples(index=False)
    ]
