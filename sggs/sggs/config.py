from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(RuntimeError):
    """Raised when configuration is invalid."""


@dataclass(slots=True)
class AppConfig:
    """Thin wrapper for dictionary-based YAML config."""

    data: dict[str, Any]
    path: Path

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


DEFAULTS: dict[str, Any] = {
    "experiment": {
        "name": "sggs",
        "output_root": "outputs",
        "seed": 42,
    },
    "dataset": {
        "root": "data/dataset",
        "metadata_csv": "",
        "splits": ["train", "val", "test"],
    },
    "features": {
        "mask_threshold": 1,
        "save_format": "csv",
    },
    "retrieval": {
        "metric": "euclidean",
        "top_k": 5,
    },
    "decision": {
        "model_type": "logistic_regression",
        "hybrid_rule_confidence_threshold": 0.8,
    },
    "reviewer": {
        "enabled": False,
        "mode": "mock",
        "max_retries": 2,
    },
    "evaluation": {
        "boundary_margin": 0.02,
        "boundary_feature": "area_ratio",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(config_path: str | Path) -> AppConfig:
    """Load YAML config and merge with defaults."""
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"Config file does not exist: {path}")

    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    if not isinstance(loaded, dict):
        raise ConfigError("Top-level config must be a mapping")

    merged = _deep_merge(DEFAULTS, loaded)
    return AppConfig(data=merged, path=path)


def save_config_snapshot(config: AppConfig, output_dir: str | Path) -> Path:
    """Save resolved config used by a run."""
    output_path = Path(output_dir) / "config_resolved.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.data, f, sort_keys=False, allow_unicode=True)
    return output_path
