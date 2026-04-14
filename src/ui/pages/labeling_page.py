from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class LabelingPage(QWidget):
    """Placeholder for batch labeling workstation."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QLabel("分级标注工作台")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(title)
        body = QLabel("批量导入、样本浏览、断点续标和筛选逻辑将在后续阶段实现。")
        body.setStyleSheet("color: #9eb1c5;")
        layout.addWidget(body)
        layout.addStretch(1)
