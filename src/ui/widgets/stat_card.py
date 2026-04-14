from __future__ import annotations

from PySide6.QtWidgets import QLabel, QFrame, QVBoxLayout


class StatCard(QFrame):
    """Simple statistic card for Dashboard panels."""

    def __init__(self, title: str, value: str, description: str, accent_color: str):
        super().__init__()
        self.setObjectName("statCard")
        self.setStyleSheet(
            f"""
            QFrame#statCard {{
                background: #18242f;
                border: 1px solid #253748;
                border-left: 4px solid {accent_color};
                border-radius: 10px;
            }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        title_label = QLabel(title)
        title_label.setStyleSheet("color: #9db2c7; font-size: 13px;")
        value_label = QLabel(value)
        value_label.setStyleSheet("font-size: 22px; font-weight: 700; color: #f4f8fc;")
        description_label = QLabel(description)
        description_label.setStyleSheet("color: #7890a7;")

        layout.addWidget(title_label)
        layout.addWidget(value_label)
        layout.addWidget(description_label)
