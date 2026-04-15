#!/usr/bin/env python3
"""Compare baseline models for wood-floor grading.

Models evaluated
----------------
  1. Dummy (majority class)   – sklearn DummyClassifier; lower-bound reference
  2. Rule-Based               – config-driven threshold rules (configs/rules.yaml)
  3. Logistic Regression      – linear probabilistic model (balanced class weights)
  4. Random Forest            – ensemble of decision trees  (balanced class weights)

All models are trained/fitted on the *train* split and evaluated on the *test*
split.  Val-split predictions are also saved for completeness.

Usage
-----
    python scripts/run_baselines.py [--config configs/default.yaml] [--rules configs/rules.yaml]

Prerequisites
-------------
    Run scripts/generate_synthetic_data.py first so that data/sggs_metadata.csv
    has valid Linux paths.

Outputs  (under outputs/baselines_<timestamp>/)
-------
    comparison_table.csv       per-model accuracy / macro-F1 / per-class F1
    comparison_table.tex       booktabs LaTeX table ready to paste into thesis
    confusion_matrix_<m>.png   one heatmap per model
    feature_importance_rf.csv  Random Forest top-20 feature importances
    predictions_<m>_test.csv   per-sample predictions per model
    metrics.json               full nested metrics dict
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.dummy import DummyClassifier

from sggs.config import load_config
from sggs.data.dataset import DatasetLoader
from sggs.decision.ml_models import MLGradingModel
from sggs.decision.rule_based import RuleBasedClassifier
from sggs.evaluation.metrics import classification_report_dict, save_confusion_matrix_plot
from sggs.features.batch import extract_features_dataframe
from sggs.features.extractor import SegmentationFeatureExtractor
from sggs.utils.io import save_json, save_table

LABELS = ["C", "B", "A"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_splits(cfg, project_root: Path):
    dataset_cfg = cfg.get("dataset", {})
    meta_csv = dataset_cfg.get("metadata_csv", "data/sggs_metadata.csv")
    meta_path = project_root / meta_csv if not Path(meta_csv).is_absolute() else Path(meta_csv)

    loader = DatasetLoader(
        dataset_root=str(project_root / dataset_cfg.get("root", "data/dataset")),
        metadata_csv=str(meta_path),
    )
    metadata = loader.load_metadata(splits=dataset_cfg.get("splits", ["train", "val", "test"]))

    extractor = SegmentationFeatureExtractor(
        mask_threshold=int(cfg.get("features", {}).get("mask_threshold", 1))
    )
    feat_df = extract_features_dataframe(metadata_df=metadata, extractor=extractor)

    train_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
    val_df   = feat_df[feat_df["split"] == "val"].reset_index(drop=True)
    test_df  = feat_df[feat_df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df, extractor.feature_names


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(
    model_name: str,
    y_true: list[str],
    y_pred: list[str],
    run_dir: Path,
) -> dict:
    metrics = classification_report_dict(y_true=y_true, y_pred=y_pred, labels=LABELS)
    save_confusion_matrix_plot(
        y_true=y_true,
        y_pred=y_pred,
        labels=LABELS,
        out_path=run_dir / f"confusion_matrix_{model_name}.png",
        title=model_name.replace("_", " ").title(),
    )
    return metrics


# ---------------------------------------------------------------------------
# LaTeX export
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Compare baseline grading models")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--rules",  default="configs/rules.yaml")
    args = parser.parse_args()

    cfg       = load_config(str(PROJECT_ROOT / args.config))
    rules_cfg = load_config(str(PROJECT_ROOT / args.rules)).data

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_ROOT / "outputs" / f"baselines_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load data --------------------------------------------------------
    print("Loading metadata and extracting features …")
    train_df, val_df, test_df, feature_names = load_splits(cfg, PROJECT_ROOT)
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
    print(f"  features={len(feature_names)}")

    all_metrics: dict[str, dict] = {}
    all_pred_dfs: dict[str, pd.DataFrame] = {}

    # ---- 1. Dummy baseline ------------------------------------------------
    print("\n[1/4] Dummy (majority-class) …")
    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy.fit(train_df[feature_names], train_df["label"])
    y_pred_d = dummy.predict(test_df[feature_names]).tolist()
    all_metrics["Dummy (majority)"] = evaluate(
        "dummy_majority", test_df["label"].tolist(), y_pred_d, run_dir
    )
    all_pred_dfs["dummy_majority"] = pd.DataFrame(
        {"sample_id": test_df["sample_id"], "label_true": test_df["label"],
         "pred_label": y_pred_d}
    )

    # ---- 2. Rule-based ----------------------------------------------------
    print("[2/4] Rule-Based classifier …")
    rule_clf = RuleBasedClassifier(rules_config=rules_cfg)
    rule_df  = rule_clf.predict_dataframe(test_df, feature_names)
    all_metrics["Rule-Based"] = evaluate(
        "rule_based", test_df["label"].tolist(), rule_df["pred_label"].tolist(), run_dir
    )
    all_pred_dfs["rule_based"] = rule_df.rename(columns={"label_true": "label_true"})

    # ---- 3. Logistic Regression -------------------------------------------
    print("[3/4] Logistic Regression …")
    lr = MLGradingModel(model_type="logistic_regression", random_state=42)
    lr.fit(train_df, feature_names)
    lr_preds, lr_probs = lr.predict(test_df)
    all_metrics["Logistic Regression"] = evaluate(
        "logistic_regression", test_df["label"].tolist(), lr_preds.tolist(), run_dir
    )
    pred_df_lr = lr.predict_dataframe(test_df)
    all_pred_dfs["logistic_regression"] = pred_df_lr
    save_table(pred_df_lr, run_dir / "predictions_logistic_regression_test.csv")

    # ---- 4. Random Forest ------------------------------------------------
    print("[4/4] Random Forest …")
    rf = MLGradingModel(model_type="random_forest", random_state=42)
    rf.fit(train_df, feature_names)
    rf_preds, rf_probs = rf.predict(test_df)
    all_metrics["Random Forest"] = evaluate(
        "random_forest", test_df["label"].tolist(), rf_preds.tolist(), run_dir
    )
    pred_df_rf = rf.predict_dataframe(test_df)
    all_pred_dfs["random_forest"] = pred_df_rf
    save_table(pred_df_rf, run_dir / "predictions_random_forest_test.csv")

    # RF feature importance
    fi_df = rf.export_feature_importance()
    save_table(fi_df.head(20), run_dir / "feature_importance_rf.csv")

    # ---- Build comparison table -------------------------------------------
    rows = []
    for model_name, m in all_metrics.items():
        rows.append({
            "Model":    model_name,
            "Acc":      round(m["accuracy"],        3),
            "Macro-P":  round(m["macro_precision"],  3),
            "Macro-R":  round(m["macro_recall"],     3),
            "Macro-F1": round(m["macro_f1"],         3),
            "F1-C":     round(m["per_class_f1"].get("C", 0.0), 3),
            "F1-B":     round(m["per_class_f1"].get("B", 0.0), 3),
            "F1-A":     round(m["per_class_f1"].get("A", 0.0), 3),
        })
    comp_df = pd.DataFrame(rows)

    save_table(comp_df, run_dir / "comparison_table.csv")
    save_latex_table(
        comp_df,
        run_dir / "comparison_table.tex",
        caption=(
            "Comparison of grading models on the held-out test set. "
            r"Bold: best per column. Macro-F1 is the primary metric."
        ),
        label="tab:model-comparison",
    )
    save_json(all_metrics, run_dir / "metrics.json")

    # ---- Print summary ----------------------------------------------------
    print("\n" + "=" * 60)
    print("RESULTS (test split)")
    print("=" * 60)
    print(comp_df.to_string(index=False))
    print(f"\nOutputs → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
