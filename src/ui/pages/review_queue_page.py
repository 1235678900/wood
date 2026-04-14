from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.ui.widgets.task_table import TaskTable


class ReviewQueuePage(QWidget):
    """Placeholder for review queue and task board."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        title = QLabel("任务看板 / 复核队列")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        layout.addWidget(title)

        body = QLabel("低置信度样本、B 类边界样本和批次漂移告警将在这里集中展示。")
        body.setStyleSheet("color: #9eb1c5;")
        layout.addWidget(body)

        table = TaskTable()
        table.set_rows([])
        layout.addWidget(table, 1)
