from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class ResultCenterPage(QWidget):
    """Placeholder for integrated result center."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QLabel("分割分级一体化结果中心")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(title)
        body = QLabel("样本检索、批次筛选、等级过滤与 CSV 导出将在后续阶段接入。")
        body.setStyleSheet("color: #9eb1c5;")
        layout.addWidget(body)
        layout.addStretch(1)
