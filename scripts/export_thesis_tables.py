#!/usr/bin/env python3
"""Aggregate experiment outputs into thesis-ready tables and figures.

Automatically finds the most recent baselines_* and ablation_* directories
under outputs/ and copies/reformats their artefacts into outputs/thesis_export/.

Usage
-----
    python scripts/export_thesis_tables.py [--baselines-dir PATH] [--ablation-dir PATH]

If --baselines-dir / --ablation-dir are omitted the script picks the most
recently created matching directory automatically.

Outputs  (all under outputs/thesis_export/)
-------
    baselines_comparison.tex      booktabs table: model comparison
    ablation_summary.tex          booktabs table: feature-group ablation
    confusion_matrix_*.png        copies of individual confusion matrices
    confusion_matrices_grid.png   2×2 grid of all four confusion matrices
    ablation_barplot.png          copy of ablation bar chart
    README.txt                    brief description of each file
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_latest(outputs_dir: Path, prefix: str) -> Path | None:
    hits = sorted(outputs_dir.glob(f"{prefix}_*"), reverse=True)
    return hits[0] if hits else None


def booktabs(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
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
    print(f"  Wrote {path.name}")


def grid_figure(image_paths: list[Path], out_path: Path, suptitle: str) -> None:
    n = len(image_paths)
    if n == 0:
        return
    cols = min(n, 2)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))

    # Normalise axes to 2-D list
    if n == 1:
        axes_grid = [[axes]]
    elif rows == 1:
        axes_grid = [list(axes)]
    else:
        axes_grid = [list(r) for r in axes]

    for idx, img_path in enumerate(image_paths):
        r, c = idx // cols, idx % cols
        ax = axes_grid[r][c]
        img = mpimg.imread(str(img_path))
        ax.imshow(img)
        title = img_path.stem.replace("confusion_matrix_", "").replace("_", " ").title()
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    # Hide spare axes
    for idx in range(n, rows * cols):
        r, c = idx // cols, idx % cols
        axes_grid[r][c].axis("off")

    fig.suptitle(suptitle, fontsize=13, y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Wrote {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Export thesis tables and figures")
    parser.add_argument("--baselines-dir", default=None,
                        help="Path to a specific baselines_* run directory")
    parser.add_argument("--ablation-dir",  default=None,
                        help="Path to a specific ablation_* run directory")
    args = parser.parse_args()

    outputs_dir  = PROJECT_ROOT / "outputs"
    export_dir   = outputs_dir / "thesis_export"
    export_dir.mkdir(parents=True, exist_ok=True)

    baselines_dir = (
        Path(args.baselines_dir) if args.baselines_dir
        else find_latest(outputs_dir, "baselines")
    )
    ablation_dir = (
        Path(args.ablation_dir) if args.ablation_dir
        else find_latest(outputs_dir, "ablation")
    )

    if baselines_dir is None and ablation_dir is None:
        print(
            "No experiment outputs found.\n"
            "Run scripts/run_baselines.py and scripts/run_ablation.py first."
        )
        return 1

    print(f"Baselines dir : {baselines_dir}")
    print(f"Ablation dir  : {ablation_dir}")
    print(f"Export target : {export_dir}\n")

    # ---- Model comparison table ------------------------------------------
    if baselines_dir and (baselines_dir / "comparison_table.csv").exists():
        df = pd.read_csv(baselines_dir / "comparison_table.csv")
        booktabs(
            df,
            export_dir / "baselines_comparison.tex",
            caption=(
                r"Performance comparison of grading models on the held-out test set. "
                r"Acc = accuracy; Macro-F1 = macro-averaged F1-score; "
                r"F1-C/B/A = per-class F1 for grades C, B, A respectively."
            ),
            label="tab:model-comparison",
        )
        # Copy confusion matrices
        cm_files = sorted(baselines_dir.glob("confusion_matrix_*.png"))
        for f in cm_files:
            dest = export_dir / f.name
            shutil.copy2(f, dest)
            print(f"  Copied {f.name}")
        # Combined grid
        if cm_files:
            grid_figure(
                cm_files,
                export_dir / "confusion_matrices_grid.png",
                "Confusion matrices — all baseline models (test split)",
            )
    else:
        print("  [SKIP] baselines comparison_table.csv not found")

    # ---- Ablation table --------------------------------------------------
    if ablation_dir and (ablation_dir / "ablation_results.csv").exists():
        df = pd.read_csv(ablation_dir / "ablation_results.csv")
        booktabs(
            df,
            export_dir / "ablation_summary.tex",
            caption=(
                r"Feature-group ablation study. "
                r"Logistic Regression trained on each feature subset independently; "
                r"evaluated on the held-out test split. "
                r"\textit{all} = full 45-feature set (upper bound)."
            ),
            label="tab:ablation",
        )
        bar_src = ablation_dir / "ablation_barplot.png"
        if bar_src.exists():
            dest = export_dir / "ablation_barplot.png"
            shutil.copy2(bar_src, dest)
            print(f"  Copied ablation_barplot.png")
    else:
        print("  [SKIP] ablation_results.csv not found")

    # ---- README ----------------------------------------------------------
    readme = [
        "Thesis export artefacts",
        "=======================",
        "",
        "baselines_comparison.tex  – LaTeX booktabs table: model comparison",
        "ablation_summary.tex      – LaTeX booktabs table: feature-group ablation",
        "confusion_matrix_*.png    – individual confusion-matrix heat-maps",
        "confusion_matrices_grid.png – 2×2 grid of all confusion matrices",
        "ablation_barplot.png      – grouped bar chart: Accuracy vs Macro-F1 per group",
        "",
        "Include in LaTeX with:  \\input{outputs/thesis_export/<file>.tex}",
        "Figures with:           \\includegraphics[width=\\linewidth]{outputs/thesis_export/<file>.png}",
    ]
    (export_dir / "README.txt").write_text("\n".join(readme), encoding="utf-8")
    print(f"  Wrote README.txt")

    print(f"\nAll thesis exports ready in: {export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
