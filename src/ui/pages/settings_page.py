from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget


class SettingsPage(QWidget):
    """Placeholder for settings form."""

    def __init__(self, config: dict):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        title = QLabel("参数与设置")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(title)

        form = QFormLayout()
        form.addRow("低置信度阈值", QLabel(str(config["review"]["confidence_threshold"])))
        form.addRow("B 类优先复核", QLabel(str(config["review"]["b_grade_priority_enabled"])))
        form.addRow("批次漂移阈值", QLabel(str(config["review"]["drift_threshold"])))
        form.addRow("数据目录", QLabel(config["paths"]["data_dir"]))
        form.addRow("模型目录", QLabel(config["paths"]["model_dir"]))
        form.addRow("Mock 模型", QLabel(str(config["analysis"]["use_mock_models"])))
        form.addRow("日志级别", QLabel(config["logging"]["level"]))
        form.addRow("自动保存", QLabel(str(config["analysis"]["auto_save"])))
        layout.addLayout(form)
        layout.addStretch(1)
