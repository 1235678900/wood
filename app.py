from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.core.database.db import DatabaseManager
from src.core.repositories.settings_repository import SettingsRepository
from src.core.utils.file_utils import ensure_demo_images, load_yaml_config
from src.core.utils.logger import setup_logging


def bootstrap() -> tuple[dict, DatabaseManager]:
    """Load configuration, prepare directories, initialize database and demo assets."""
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    config = load_yaml_config(config_path)

    setup_logging(
        log_dir=PROJECT_ROOT / config["paths"]["log_dir"],
        level=config["logging"]["level"],
        log_file_name=Path(config["logging"]["file"]).name,
    )

    db_manager = DatabaseManager(
        db_path=PROJECT_ROOT / config["paths"]["db_path"],
        schema_path=PROJECT_ROOT / "src" / "core" / "database" / "schema.sql",
    )
    db_manager.initialize()

    settings_repository = SettingsRepository(db_manager)
    settings_repository.seed_defaults_from_config(config)

    ensure_demo_images(PROJECT_ROOT / config["paths"]["demo_image_dir"])
    return config, db_manager


def main() -> int:
    """Application entrypoint."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        print("PySide6 未安装，请先执行 `pip install -r requirements.txt`。")
        print(f"导入错误：{exc}")
        return 1

    from src.ui.main_window import MainWindow

    config, db_manager = bootstrap()
    app = QApplication(sys.argv)
    app.setApplicationName(config["app"]["name"])

    window = MainWindow(config=config, db_manager=db_manager)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
