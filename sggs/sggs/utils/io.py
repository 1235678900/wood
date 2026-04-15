from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_TABLE_FORMATS = {"csv", "parquet"}


def create_run_dir(output_root: str | Path, experiment_name: str) -> Path:
    """Create timestamped run output directory."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_root) / f"{experiment_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_table(df: pd.DataFrame, path: str | Path, fmt: str = "csv") -> Path:
    """Save dataframe as CSV or parquet."""
    fmt = fmt.lower()
    if fmt not in SUPPORTED_TABLE_FORMATS:
        raise ValueError(f"Unsupported format: {fmt}")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    return out


def save_json(data: dict[str, Any] | list[dict[str, Any]], path: str | Path) -> Path:
    """Save JSON with pretty formatting."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out
