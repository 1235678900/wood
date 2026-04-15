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
from sggs.utils.io import create_run_dir, save_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract SGGS features from image+mask dataset")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--rules", default="configs/rules.yaml", help="Path to rules config")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    rules_cfg = load_config(args.rules).data

    run_dir = create_run_dir(cfg.get("experiment", {}).get("output_root", "outputs"), "extract_features")
    save_config_snapshot(cfg, run_dir)

    pipeline = SGGSPipeline(cfg, rules_config=rules_cfg)
    metadata = pipeline.load_metadata()
    artifacts = pipeline.build_features(metadata)

    save_table(artifacts.train_features, Path(run_dir) / "features_train.csv", fmt="csv")
    save_table(artifacts.val_features, Path(run_dir) / "features_val.csv", fmt="csv")
    save_table(artifacts.test_features, Path(run_dir) / "features_test.csv", fmt="csv")

    print(f"Feature extraction completed. Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
