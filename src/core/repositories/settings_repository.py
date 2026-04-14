from __future__ import annotations

import json

from src.core.database.db import DatabaseManager


class SettingsRepository:
    """Persistent storage for configurable runtime parameters."""

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def set(self, key: str, value: object, value_type: str = "string") -> None:
        payload = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
        self.db_manager.execute(
            """
            INSERT INTO settings (key, value, value_type)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value=excluded.value,
                value_type=excluded.value_type,
                updated_at=CURRENT_TIMESTAMP
            """,
            (key, payload, value_type),
        )

    def get_all(self) -> dict[str, str]:
        rows = self.db_manager.fetch_all("SELECT key, value FROM settings ORDER BY key")
        return {row["key"]: row["value"] for row in rows}

    def seed_defaults_from_config(self, config: dict) -> None:
        defaults = {
            "confidence_threshold": config["review"]["confidence_threshold"],
            "b_grade_priority_enabled": config["review"]["b_grade_priority_enabled"],
            "drift_threshold": config["review"]["drift_threshold"],
            "data_dir": config["paths"]["data_dir"],
            "model_dir": config["paths"]["model_dir"],
            "use_mock_models": config["analysis"]["use_mock_models"],
            "log_level": config["logging"]["level"],
            "auto_save": config["analysis"]["auto_save"],
        }
        for key, value in defaults.items():
            value_type = type(value).__name__
            self.set(key, value, value_type=value_type)
