#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sggs.config import load_config, save_config_snapshot
from sggs.evaluation.metrics import classification_report_dict, save_confusion_matrix_plot
from sggs.pipeline.pipeline import SGGSPipeline
from sggs.utils.io import create_run_dir, save_json, save_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate SGGS ML baseline")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--rules", default="configs/rules.yaml", help="Path to rules config")
    return parser.parse_args()


def evaluate_split(pipeline: SGGSPipeline, split_df, split_name: str, out_dir: Path) -> dict:
    pred_df = pipeline.ml_model.predict_dataframe(split_df)
    metrics = classification_report_dict(
        y_true=pred_df["label_true"].tolist(),
        y_pred=pred_df["pred_label"].tolist(),
        labels=pipeline.labels,
    )
    save_table(pred_df, out_dir / f"predictions_{split_name}.csv")
    save_confusion_matrix_plot(
        y_true=pred_df["label_true"].tolist(),
        y_pred=pred_df["pred_label"].tolist(),
        labels=pipeline.labels,
        out_path=out_dir / f"confusion_matrix_{split_name}.png",
        title=f"ML Baseline - {split_name}",
    )
    return metrics


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    rules_cfg = load_config(args.rules).data

    run_dir = create_run_dir(cfg.get("experiment", {}).get("output_root", "outputs"), "train_ml")
    save_config_snapshot(cfg, run_dir)

    pipeline = SGGSPipeline(cfg, rules_config=rules_cfg)
    metadata = pipeline.load_metadata()
    artifacts = pipeline.build_features(metadata)

    pipeline.fit(artifacts.train_features, artifacts.feature_names)
    pipeline.ml_model.save(run_dir / "ml_model.joblib")

    metrics = {
        "val": evaluate_split(pipeline, artifacts.val_features, "val", run_dir),
        "test": evaluate_split(pipeline, artifacts.test_features, "test", run_dir),
    }

    fi = pipeline.ml_model.export_feature_importance()
    save_table(fi, run_dir / "feature_importance.csv")

    save_json(metrics, run_dir / "metrics.json")
    print(f"ML training completed. Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
