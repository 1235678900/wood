#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sggs.config import load_config, save_config_snapshot
from sggs.pipeline.pipeline import SGGSPipeline
from sggs.utils.io import create_run_dir, save_json, save_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SGGS case-based retrieval")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--rules", default="configs/rules.yaml", help="Path to rules config")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Query split")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    rules_cfg = load_config(args.rules).data

    run_dir = create_run_dir(cfg.get("experiment", {}).get("output_root", "outputs"), "eval_retrieval")
    save_config_snapshot(cfg, run_dir)

    pipeline = SGGSPipeline(cfg, rules_config=rules_cfg)
    metadata = pipeline.load_metadata()
    artifacts = pipeline.build_features(metadata)

    pipeline.retriever.fit(artifacts.train_features, artifacts.feature_names)
    query_df = artifacts.val_features if args.split == "val" else artifacts.test_features

    metrics = pipeline.retriever.evaluate(query_df)
    details = pipeline.retriever.query_dataframe(query_df)

    save_json(metrics, run_dir / "metrics.json")
    save_table(details, run_dir / "retrieval_details.csv")

    print(f"Retrieval evaluation completed. Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
