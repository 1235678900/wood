#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split


SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    ".anaconda3",
    ".miniconda3",
    ".pytest_cache",
    "__pycache__",
    "node_modules",
    "Library",
    ".Trash",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(slots=True)
class PreparedResult:
    metadata_path: Path
    report_path: Path
    report: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare SGGS metadata CSV from raw labels file")
    parser.add_argument("--input", required=True, help="Raw labels CSV path")
    parser.add_argument("--output", default="data/sggs_metadata.csv", help="Standardized metadata CSV path")
    parser.add_argument(
        "--report",
        default="data/sggs_metadata_report.json",
        help="Validation report JSON path",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio")
    parser.add_argument(
        "--search-root",
        action="append",
        default=[],
        help="Additional search root for resolving image/mask files (can be repeated)",
    )
    parser.add_argument(
        "--image-dir",
        action="append",
        default=[],
        help="Preferred image directory (can be repeated)",
    )
    parser.add_argument(
        "--mask-dir",
        action="append",
        default=[],
        help="Preferred mask directory (can be repeated)",
    )
    return parser.parse_args()


def _pick_column(columns: Iterable[str], candidates: list[str]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for key in candidates:
        if key in lowered:
            return lowered[key]
    return None


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    sample_id_col = _pick_column(cols, ["sample_id", "id", "sample", "name"])
    image_col = _pick_column(
        cols,
        [
            "image_path",
            "image_name",
            "image",
            "img_path",
            "img",
            "filename",
            "file_name",
            "image_file",
            "filepath",
            "path",
        ],
    )
    mask_col = _pick_column(
        cols,
        ["mask_path", "mask", "mask_file", "mask_name", "segmentation_path", "seg_path"],
    )
    label_col = _pick_column(cols, ["label", "grade", "class", "target", "y"])
    split_col = _pick_column(cols, ["split", "set", "subset", "partition", "phase"])

    if image_col is None:
        raise ValueError("Cannot find image column in input labels file")
    if label_col is None:
        raise ValueError("Cannot find label column in input labels file")

    out = pd.DataFrame()
    out["image_raw"] = df[image_col].astype(str).str.strip()
    out["label"] = df[label_col].astype(str).str.strip()

    if sample_id_col is not None:
        out["sample_id"] = df[sample_id_col].astype(str).str.strip()
    else:
        out["sample_id"] = out["image_raw"].apply(lambda x: Path(x).stem if x else "")
        dup_counts: dict[str, int] = {}
        sample_ids: list[str] = []
        for idx, sid in enumerate(out["sample_id"].tolist()):
            base = sid if sid else f"sample_{idx}"
            c = dup_counts.get(base, 0)
            if c == 0:
                sample_ids.append(base)
            else:
                sample_ids.append(f"{base}_{c}")
            dup_counts[base] = c + 1
        out["sample_id"] = sample_ids

    if mask_col is not None:
        out["mask_raw"] = df[mask_col].astype(str).str.strip()
    else:
        out["mask_raw"] = ""

    if split_col is not None:
        out["split_raw"] = df[split_col].astype(str).str.strip().str.lower()
    else:
        out["split_raw"] = ""

    return out


def _default_search_roots(repo_root: Path) -> list[Path]:
    roots = [repo_root]
    desktop_root = Path.home() / "Desktop"
    sibling_project = Path.home() / "wood_grading_labeler" / "wood_floor_grading_system"

    if desktop_root.exists():
        roots.append(desktop_root)
    if sibling_project.exists():
        roots.append(sibling_project)
    return roots


def _collect_files_by_name(search_roots: list[Path], preferred_dirs: list[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    preferred_set = {p.resolve() for p in preferred_dirs if p.exists()}

    # Preferred dirs first, so candidate ranking is deterministic and relevant.
    for pdir in sorted(preferred_set):
        for f in sorted(pdir.glob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                index.setdefault(f.name.lower(), []).append(f.resolve())

    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith(".")]
            dpath = Path(dirpath)
            for fn in filenames:
                if fn.startswith("."):
                    continue
                fpath = dpath / fn
                if fpath.suffix.lower() not in IMAGE_EXTS:
                    continue
                key = fn.lower()
                resolved = fpath.resolve()
                bucket = index.setdefault(key, [])
                if resolved not in bucket:
                    bucket.append(resolved)
    return index


def _resolve_existing_path(raw: str, base_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p.resolve()
    rel = (base_dir / p).resolve()
    if rel.exists():
        return rel
    return None


def _rank_candidates(candidates: list[Path], preferred_dirs: list[Path]) -> list[Path]:
    preferred_resolved = [p.resolve() for p in preferred_dirs if p.exists()]

    def score(path: Path) -> tuple[int, str]:
        path_res = path.resolve()
        preferred_hit = any(path_res.is_relative_to(pref) for pref in preferred_resolved)
        # Higher score for preferred dirs, then lexical order for stability.
        return (1 if preferred_hit else 0, str(path_res))

    return sorted(candidates, key=score, reverse=True)


def _candidate_mask_names(image_name: str) -> list[str]:
    stem = Path(image_name).stem.lower()
    plain = stem.replace("_cropped", "")
    return [
        f"{stem}_mask.png",
        f"{plain}_mask.png",
        f"{stem}.png",
        f"{plain}.png",
        f"{stem}_mask.jpg",
        f"{plain}_mask.jpg",
    ]


def _normalize_split_values(values: pd.Series) -> pd.Series:
    mapping = {
        "train": "train",
        "training": "train",
        "tr": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "dev": "val",
        "test": "test",
        "te": "test",
    }
    return values.str.lower().map(mapping).fillna("")


def _stratified_split(df: pd.DataFrame, seed: int, train_ratio: float, val_ratio: float, test_ratio: float) -> pd.Series:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    if df.empty:
        return pd.Series([], dtype=str)

    y = df["label"].astype(str)
    holdout_ratio = val_ratio + test_ratio
    stratify_1 = y if y.value_counts().min() >= 2 else None

    train_idx, hold_idx = train_test_split(
        df.index.to_numpy(),
        test_size=holdout_ratio,
        random_state=seed,
        stratify=stratify_1,
    )

    hold_df = df.loc[hold_idx]
    hold_y = hold_df["label"].astype(str)
    val_frac_within_hold = val_ratio / holdout_ratio if holdout_ratio > 0 else 0.5
    stratify_2 = hold_y if (not hold_df.empty and hold_y.value_counts().min() >= 2) else None

    try:
        val_idx, test_idx = train_test_split(
            hold_df.index.to_numpy(),
            test_size=1.0 - val_frac_within_hold,
            random_state=seed,
            stratify=stratify_2,
        )
    except ValueError:
        val_idx, test_idx = train_test_split(
            hold_df.index.to_numpy(),
            test_size=1.0 - val_frac_within_hold,
            random_state=seed,
            stratify=None,
        )

    split = pd.Series(index=df.index, dtype=str)
    split.loc[train_idx] = "train"
    split.loc[val_idx] = "val"
    split.loc[test_idx] = "test"
    return split


def prepare_labels(
    input_csv: Path,
    output_csv: Path,
    report_json: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    search_roots: list[Path],
    preferred_image_dirs: list[Path],
    preferred_mask_dirs: list[Path],
) -> PreparedResult:
    raw_df = pd.read_csv(input_csv)
    norm_df = _normalize_columns(raw_df)

    image_index = _collect_files_by_name(search_roots=search_roots, preferred_dirs=preferred_image_dirs)
    mask_index = _collect_files_by_name(search_roots=search_roots, preferred_dirs=preferred_mask_dirs)

    resolved_rows: list[dict[str, str]] = []
    missing_image_rows: list[dict[str, str]] = []
    missing_mask_rows: list[dict[str, str]] = []
    unreadable_rows: list[dict[str, str]] = []
    shape_mismatch_rows: list[dict[str, str]] = []

    for row in norm_df.itertuples(index=False):
        image_raw = str(row.image_raw).strip()
        mask_raw = str(row.mask_raw).strip()
        sample_id = str(row.sample_id).strip()
        label = str(row.label).strip()
        split_raw = str(row.split_raw).strip()

        # Resolve image path.
        image_path = _resolve_existing_path(image_raw, input_csv.parent)
        if image_path is None:
            candidates = image_index.get(Path(image_raw).name.lower(), [])
            if candidates:
                image_path = _rank_candidates(candidates, preferred_image_dirs)[0]

        if image_path is None:
            missing_image_rows.append({"sample_id": sample_id, "image_raw": image_raw})
            continue

        # Resolve mask path.
        mask_path = _resolve_existing_path(mask_raw, input_csv.parent) if mask_raw else None
        if mask_path is None:
            # 1) same directory as image
            for cname in _candidate_mask_names(image_path.name):
                cand = image_path.parent / cname
                if cand.exists():
                    mask_path = cand.resolve()
                    break

        if mask_path is None:
            # 2) sibling mask directory next to image directory
            parent_name = image_path.parent.name.lower()
            sibling_mask_dirs = []
            if "image" in parent_name:
                sibling_mask_dirs.append(image_path.parent.parent / parent_name.replace("image", "mask"))
                sibling_mask_dirs.append(image_path.parent.parent / parent_name.replace("images", "masks"))
            sibling_mask_dirs.extend(preferred_mask_dirs)
            for mdir in sibling_mask_dirs:
                if not mdir.exists():
                    continue
                for cname in _candidate_mask_names(image_path.name):
                    cand = mdir / cname
                    if cand.exists():
                        mask_path = cand.resolve()
                        break
                if mask_path is not None:
                    break

        if mask_path is None:
            # 3) global mask filename index
            for cname in _candidate_mask_names(image_path.name):
                candidates = mask_index.get(cname.lower(), [])
                if candidates:
                    mask_path = _rank_candidates(candidates, preferred_mask_dirs)[0]
                    break

        if mask_path is None:
            missing_mask_rows.append({"sample_id": sample_id, "image_path": str(image_path)})
            continue

        image_arr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask_arr = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image_arr is None or mask_arr is None:
            unreadable_rows.append(
                {
                    "sample_id": sample_id,
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                }
            )
            continue
        if image_arr.shape[:2] != mask_arr.shape[:2]:
            shape_mismatch_rows.append(
                {
                    "sample_id": sample_id,
                    "image_shape": f"{image_arr.shape[0]}x{image_arr.shape[1]}",
                    "mask_shape": f"{mask_arr.shape[0]}x{mask_arr.shape[1]}",
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                }
            )
            continue

        resolved_rows.append(
            {
                "sample_id": sample_id,
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "split_raw": split_raw,
                "label": label,
            }
        )

    resolved_df = pd.DataFrame(resolved_rows)
    if resolved_df.empty:
        raise RuntimeError("No valid rows found after resolving image and mask paths")

    split_norm = _normalize_split_values(resolved_df["split_raw"].fillna("").astype(str))
    if (split_norm != "").all():
        resolved_df["split"] = split_norm
    else:
        resolved_df["split"] = _stratified_split(
            resolved_df,
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

    final_df = resolved_df[["sample_id", "image_path", "mask_path", "split", "label"]].copy()
    final_df = final_df.drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_csv, index=False)

    label_dist = final_df["label"].value_counts().to_dict()
    split_dist = final_df["split"].value_counts().to_dict()

    report = {
        "input_csv": str(input_csv.resolve()),
        "output_csv": str(output_csv.resolve()),
        "total_rows": int(len(raw_df)),
        "valid_rows": int(len(final_df)),
        "dropped_rows": int(len(raw_df) - len(final_df)),
        "missing_images": int(len(missing_image_rows)),
        "missing_masks": int(len(missing_mask_rows)),
        "unreadable_pairs": int(len(unreadable_rows)),
        "shape_mismatched_pairs": int(len(shape_mismatch_rows)),
        "label_distribution": label_dist,
        "split_distribution": split_dist,
        "search_roots": [str(p.resolve()) for p in search_roots if p.exists()],
        "preferred_image_dirs": [str(p.resolve()) for p in preferred_image_dirs if p.exists()],
        "preferred_mask_dirs": [str(p.resolve()) for p in preferred_mask_dirs if p.exists()],
        "missing_image_examples": missing_image_rows[:20],
        "missing_mask_examples": missing_mask_rows[:20],
        "unreadable_examples": unreadable_rows[:20],
        "shape_mismatch_examples": shape_mismatch_rows[:20],
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return PreparedResult(metadata_path=output_csv, report_path=report_json, report=report)


def main() -> int:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    input_csv = Path(args.input).expanduser().resolve()
    output_csv = (repo_root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    report_json = (repo_root / args.report).resolve() if not Path(args.report).is_absolute() else Path(args.report)

    preferred_image_dirs = [Path(p).expanduser().resolve() for p in args.image_dir]
    preferred_mask_dirs = [Path(p).expanduser().resolve() for p in args.mask_dir]

    # Add common local defaults to improve auto-resolution with minimal user input.
    default_image_dirs = [
        repo_root / "data" / "showcase_images",
        repo_root / "data" / "demo_images",
        Path.home() / "wood_grading_labeler" / "wood_floor_grading_system" / "data" / "showcase_images",
    ]
    default_mask_dirs = [
        repo_root / "data" / "showcase_masks",
        repo_root / "data" / "masks",
        Path.home() / "wood_grading_labeler" / "wood_floor_grading_system" / "data" / "showcase_masks",
    ]
    for p in default_image_dirs:
        if p.exists() and p not in preferred_image_dirs:
            preferred_image_dirs.append(p)
    for p in default_mask_dirs:
        if p.exists() and p not in preferred_mask_dirs:
            preferred_mask_dirs.append(p)

    search_roots = _default_search_roots(repo_root)
    for p in args.search_root:
        pp = Path(p).expanduser().resolve()
        if pp.exists() and pp not in search_roots:
            search_roots.append(pp)

    result = prepare_labels(
        input_csv=input_csv,
        output_csv=output_csv,
        report_json=report_json,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        search_roots=search_roots,
        preferred_image_dirs=preferred_image_dirs,
        preferred_mask_dirs=preferred_mask_dirs,
    )

    print("Prepared SGGS metadata successfully")
    print(f"metadata_csv: {result.metadata_path}")
    print(f"report_json: {result.report_path}")
    print("summary:")
    print(json.dumps(result.report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
