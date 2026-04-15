from __future__ import annotations

from pathlib import Path

from sggs.config import load_config


def test_load_config_works(tmp_path: Path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("experiment:\n  output_root: outputs_test\n", encoding="utf-8")

    cfg = load_config(cfg_path)

    assert cfg.get("experiment")["output_root"] == "outputs_test"
    assert "dataset" in cfg.data
