#!/usr/bin/env python3
"""Feature-group ablation study for wood-floor grading.

Tests Logistic Regression trained on six feature subsets to quantify the
contribution of each feature group to grading accuracy.

Feature groups
--------------
  geometric   area, perimeter, bbox, convex hull, compactness, solidity, extent
  topology    connected components, holes, Euler number
  boundary    boundary length, complexity, contour roughness, shape irregularity
  color       RGB / HSV / LAB mean & std within the segmented region
  spatial     centroid, occupancy ratios, region spread
  all         all 45 features combined (upper-bound reference)

Usage
-----
    python scripts/run_ablation.py [--config configs/default.yaml]

Prerequisites
-------------
    Run scripts/generate_synthetic_data.py first.

Outputs  (under outputs/ablation_<timestamp>/)
-------
    ablation_results.csv    per-group accuracy / macro-F1 / per-class F1
    ablation_table.tex      booktabs LaTeX table
    ablation_barplot.png    grouped bar chart (Accuracy vs Macro-F1)
    features_cache.csv      extracted features saved for reuse
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sggs.config import load_config
from sggs.data.dataset import DatasetLoader
from sggs.decision.ml_models import MLGradingModel
from sggs.evaluation.metrics import classification_report_dict
from sggs.features.batch import extract_features_dataframe
from sggs.features.extractor import SegmentationFeatureExtractor
from sggs.utils.io import save_table

LABELS = ["C", "B", "A"]

# ---------------------------------------------------------------------------
# Feature group definitions
# (must be a subset of SegmentationFeatureExtractor.feature_names)
# ---------------------------------------------------------------------------
FEATURE_GROUPS: dict[str, list[str]] = {
    "geometric": [
        "target_area", "area_ratio", "perimeter", "compactness",
        "bbox_width", "bbox_height", "bbox_aspect_ratio",
        "convex_hull_area", "solidity", "extent",
    ],
    "topology": [
        "num_components", "largest_component_ratio",
        "hole_count", "euler_number",
    ],
    "boundary": [
        "boundary_length", "boundary_complexity",
        "contour_roughness", "shape_irregularity",
    ],
    "color": [
        "mean_r", "mean_g", "mean_b",
        "std_r",  "std_g",  "std_b",
        "mean_h", "mean_s", "mean_v",
        "std_h",  "std_s",  "std_v",
        "gray_mean", "gray_std",
        "lab_mean_l", "lab_mean_a", "lab_mean_b",
        "lab_std_l",  "lab_std_a",  "lab_std_b",
    ],
    "spatial": [
        "centroid_x_norm", "centroid_y_norm",
        "horizontal_occupancy_ratio", "vertical_occupancy_ratio",
        "region_spread_width", "region_spread_height",
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_features(cfg, project_root: Path, cache_path: Path | None = None):
    """Extract features for all splits; optionally cache to CSV."""
    if cache_path and cache_path.exists():
        print(f"  Loading cached features from {cache_path.name} …")
        feat_df = pd.read_csv(cache_path)
    else:
        dataset_cfg = cfg.get("dataset", {})
        meta_csv = dataset_cfg.get("metadata_csv", "data/sggs_metadata.csv")
        meta_path = (
            project_root / meta_csv
            if not Path(meta_csv).is_absolute()
            else Path(meta_csv)
        )
        loader = DatasetLoader(
            dataset_root=str(project_root / dataset_cfg.get("root", "data/dataset")),
            metadata_csv=str(meta_path),
        )
        metadata = loader.load_metadata(
            splits=dataset_cfg.get("splits", ["train", "val", "test"])
        )
        extractor = SegmentationFeatureExtractor(
            mask_threshold=int(cfg.get("features", {}).get("mask_threshold", 1))
        )
        feat_df = extract_features_dataframe(metadata_df=metadata, extractor=extractor)
        if cache_path:
            save_table(feat_df, cache_path)
            print(f"  Cached features → {cache_path}")

    train_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
    test_df  = feat_df[feat_df["split"] == "test"].reset_index(drop=True)
    all_feature_names = SegmentationFeatureExtractor().feature_names
    return train_df, test_df, all_feature_names


def save_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    n = len(df.columns)
    col_spec = "l" + "c" * (n - 1)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        " & ".join(str(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.values]
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_ablation(df: pd.DataFrame, out_path: Path) -> None:
    groups   = df["Group"].tolist()
    accuracy = df["Accuracy"].tolist()
    macro_f1 = df["Macro-F1"].tolist()

    x = list(range(len(groups)))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar([i - w / 2 for i in x], accuracy, w,
                   label="Accuracy", color="#4C72B0", alpha=0.88)
    bars2 = ax.bar([i + w / 2 for i in x], macro_f1, w,
                   label="Macro-F1", color="#DD8452", alpha=0.88)

    ax.set_xlabel("Feature Group", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Feature-Group Ablation Study (Logistic Regression, test split)",
                 fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for bar in (*bars1, *bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"  Saved bar chart → {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Feature-group ablation for wood grading")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(str(PROJECT_ROOT / args.config))
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_ROOT / "outputs" / f"ablation_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cache_path = run_dir / "features_cache.csv"
    print("Loading data and extracting features …")
    train_df, test_df, all_feature_names = load_features(cfg, PROJECT_ROOT, cache_path)
    print(f"  train={len(train_df)}  test={len(test_df)}")

    # Build groups dict; add "all" as final row
    groups = {**FEATURE_GROUPS, "all": all_feature_names}

    rows = []
    for group_name, candidates in groups.items():
        valid = [f for f in candidates if f in train_df.columns]
        if not valid:
            print(f"  [SKIP] {group_name}: no valid features in dataframe")
            continue

        print(f"  Training LR on '{group_name}' ({len(valid)} features) …")
        model = MLGradingModel(model_type="logistic_regression", random_state=42)
        model.fit(train_df, valid)
        preds, _ = model.predict(test_df)
        m = classification_report_dict(
            y_true=test_df["label"].tolist(),
            y_pred=preds.tolist(),
            labels=LABELS,
        )
        rows.append({
            "Group":    group_name,
            "#Feat":    len(valid),
            "Accuracy": round(m["accuracy"],       3),
            "Macro-F1": round(m["macro_f1"],       3),
            "F1-C":     round(m["per_class_f1"].get("C", 0.0), 3),
            "F1-B":     round(m["per_class_f1"].get("B", 0.0), 3),
            "F1-A":     round(m["per_class_f1"].get("A", 0.0), 3),
        })

    result_df = pd.DataFrame(rows)
    save_table(result_df, run_dir / "ablation_results.csv")
    save_latex_table(
        result_df,
        run_dir / "ablation_table.tex",
        caption=(
            r"Feature-group ablation study. Logistic Regression trained on each subset; "
            r"evaluated on the held-out test split. "
            r"\textit{all} = full 45-feature set."
        ),
        label="tab:ablation",
    )
    plot_ablation(result_df, run_dir / "ablation_barplot.png")

    print("\n" + "=" * 60)
    print("ABLATION RESULTS (test split)")
    print("=" * 60)
    print(result_df.to_string(index=False))
    print(f"\nOutputs → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
