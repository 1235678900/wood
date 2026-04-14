from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget


class ModelPage(QWidget):
    """Placeholder for model management."""

    def __init__(self, config: dict):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QLabel("模型管理")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(title)

        form = QFormLayout()
        form.addRow("当前分割模型版本", QLabel(config["models"]["segmentation_version"]))
        form.addRow("当前分等模型版本", QLabel(config["models"]["classification_version"]))
        form.addRow("模型加载状态", QLabel("已加载"))
        form.addRow("模型更新时间", QLabel("首次启动后记录"))
        form.addRow("模型验证状态", QLabel(config["models"]["validation_status"]))
        layout.addLayout(form)
        layout.addStretch(1)
