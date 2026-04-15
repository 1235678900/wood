#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sggs.config import load_config, save_config_snapshot
from sggs.evaluation.metrics import save_confusion_matrix_plot
from sggs.pipeline.pipeline import SGGSPipeline
from sggs.utils.io import create_run_dir, save_json, save_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full SGGS pipeline")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--rules", default="configs/rules.yaml", help="Path to rules config")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Evaluation split")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    rules_cfg = load_config(args.rules).data

    run_dir = create_run_dir(cfg.get("experiment", {}).get("output_root", "outputs"), "run_pipeline")
    save_config_snapshot(cfg, run_dir)

    pipeline = SGGSPipeline(cfg, rules_config=rules_cfg)
    metadata = pipeline.load_metadata()
    artifacts = pipeline.build_features(metadata)
    pipeline.fit(artifacts.train_features, artifacts.feature_names)

    split_df = artifacts.val_features if args.split == "val" else artifacts.test_features
    result = pipeline.run_split(split_df, artifacts.feature_names, split_name=args.split)

    save_table(result.predictions, Path(run_dir) / "predictions.csv")
    save_json(result.metrics, Path(run_dir) / "metrics.json")
    save_json(result.retrieval_examples, Path(run_dir) / "retrieval_examples.json")

    save_confusion_matrix_plot(
        y_true=result.predictions["label_true"].tolist(),
        y_pred=result.predictions["final_prediction"].tolist(),
        labels=pipeline.labels,
        out_path=Path(run_dir) / "confusion_matrix.png",
        title=f"SGGS Full Pipeline ({args.split})",
    )

    fi = pipeline.ml_model.export_feature_importance()
    save_table(fi, Path(run_dir) / "feature_importance.csv")

    pipeline.retriever.save(Path(run_dir) / "retriever.joblib")
    pipeline.ml_model.save(Path(run_dir) / "ml_model.joblib")

    print(f"Full pipeline run completed. Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
