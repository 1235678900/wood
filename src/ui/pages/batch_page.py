from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class BatchPage(QWidget):
    """Placeholder for batch statistics."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QLabel("批次管理与统计")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(title)
        body = QLabel("批次列表、A/B/C 占比、均值置信度和漂移报表将在后续阶段实现。")
        body.setStyleSheet("color: #9eb1c5;")
        layout.addWidget(body)
        layout.addStretch(1)
