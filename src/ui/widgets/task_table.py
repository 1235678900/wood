from __future__ import annotations

from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem


class TaskTable(QTableWidget):
    """Shared table widget for recent tasks and review items."""

    COLUMNS = ["任务编号", "样本编号", "批次编号", "状态", "优先级", "更新时间"]

    def __init__(self):
        super().__init__(0, len(self.COLUMNS))
        self.setHorizontalHeaderLabels(self.COLUMNS)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().setVisible(False)
        self.setAlternatingRowColors(True)
        self.setStyleSheet(
            """
            QTableWidget {
                background: #18242f;
                alternate-background-color: #14202a;
                border: 1px solid #243544;
                gridline-color: #233442;
            }
            QHeaderView::section {
                background: #223140;
                color: #dce7f2;
                padding: 8px;
                border: none;
            }
            """
        )

    def set_rows(self, rows: list[dict]) -> None:
        self.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = [
                row.get("task_id", "-"),
                row.get("sample_id", "-"),
                row.get("batch_id", "-"),
                row.get("task_status", row.get("review_status", "-")),
                str(row.get("priority", row.get("review_priority", "-"))),
                row.get("updated_at", row.get("created_at", "-")),
            ]
            for col_index, value in enumerate(values):
                self.setItem(row_index, col_index, QTableWidgetItem(str(value)))
