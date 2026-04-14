from __future__ import annotations

from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from src.ui.widgets.stat_card import StatCard
from src.ui.widgets.task_table import TaskTable


class DashboardPage(QWidget):
    """Dashboard skeleton showing runtime status and quick overview."""

    def __init__(self, config: dict, db_manager):
        super().__init__()
        self.config = config
        self.db_manager = db_manager
        self.task_table = TaskTable()
        self.cards: list[StatCard] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(24, 24, 24, 24)
        root_layout.setSpacing(16)

        title = QLabel("系统总览 Dashboard")
        title.setStyleSheet("font-size: 24px; font-weight: 700; color: #f3f7fb;")
        subtitle = QLabel("展示系统状态、批次概览、复核压力和最近任务。")
        subtitle.setStyleSheet("color: #94a9bc;")
        root_layout.addWidget(title)
        root_layout.addWidget(subtitle)

        card_grid = QGridLayout()
        card_grid.setSpacing(14)
        items = [
            ("系统运行状态", "正常", "主进程可用 / 日志已初始化", "#2d8f6f"),
            ("模型状态", "已加载", "当前为 mock 模型", "#4677a8"),
            ("当前批次数", "0", "等待后续导入流程接入", "#8f6a2d"),
            ("待复核样本", "0", "复核规则将在下一阶段联调", "#97514f"),
            ("等级占比", "A:0 B:0 C:0", "批次分析后自动更新", "#536a8e"),
            ("告警数量", "0", "失败 / 超时任务为 0", "#7a5f2c"),
        ]

        for index, (label, value, description, accent) in enumerate(items):
            card = StatCard(title=label, value=value, description=description, accent_color=accent)
            card_grid.addWidget(card, index // 3, index % 3)
            self.cards.append(card)
        root_layout.addLayout(card_grid)

        task_title = QLabel("最近任务")
        task_title.setStyleSheet("font-size: 16px; font-weight: 600; margin-top: 8px;")
        root_layout.addWidget(task_title)
        self.task_table.set_rows([])
        root_layout.addWidget(self.task_table, 1)
