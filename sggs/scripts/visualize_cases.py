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
from sggs.utils.io import create_run_dir, save_json
from sggs.visualization.plots import save_retrieval_grid, save_sample_visualization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate qualitative SGGS visualizations")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--rules", default="configs/rules.yaml", help="Path to rules config")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Split")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to visualize")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    rules_cfg = load_config(args.rules).data

    run_dir = create_run_dir(cfg.get("experiment", {}).get("output_root", "outputs"), "visualize_cases")
    save_config_snapshot(cfg, run_dir)

    pipeline = SGGSPipeline(cfg, rules_config=rules_cfg)
    metadata = pipeline.load_metadata()
    artifacts = pipeline.build_features(metadata)
    pipeline.fit(artifacts.train_features, artifacts.feature_names)

    split_df = artifacts.val_features if args.split == "val" else artifacts.test_features
    split_df = split_df.head(args.num_samples).reset_index(drop=True)

    records = []
    for row in split_df.itertuples(index=False):
        feature_summary = {f: float(getattr(row, f)) for f in artifacts.feature_names}
        sample_path = Path(run_dir) / f"sample_{row.sample_id}.png"
        save_sample_visualization(
            image_path=row.image_path,
            mask_path=row.mask_path,
            feature_summary=feature_summary,
            out_path=sample_path,
        )

        vector = split_df.loc[split_df["sample_id"] == row.sample_id, artifacts.feature_names].to_numpy()[0]
        neighbors = pipeline.retriever.query(vector, exclude_sample_id=str(row.sample_id))

        neighbor_rows = []
        for n in neighbors:
            train_row = artifacts.train_features[artifacts.train_features["sample_id"] == n.sample_id].iloc[0]
            neighbor_rows.append(
                {
                    "sample_id": n.sample_id,
                    "label": n.label,
                    "score": n.score,
                    "image_path": train_row["image_path"],
                    "mask_path": train_row["mask_path"],
                }
            )

        retrieval_path = Path(run_dir) / f"retrieval_{row.sample_id}.png"
        save_retrieval_grid(
            query_image=row.image_path,
            query_mask=row.mask_path,
            neighbor_rows=neighbor_rows,
            out_path=retrieval_path,
        )

        records.append(
            {
                "sample_id": str(row.sample_id),
                "sample_vis": str(sample_path),
                "retrieval_vis": str(retrieval_path),
            }
        )

    save_json(records, Path(run_dir) / "visualization_index.json")
    print(f"Visualization completed. Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
