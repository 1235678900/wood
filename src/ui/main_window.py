from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.ui.pages.batch_page import BatchPage
from src.ui.pages.dashboard_page import DashboardPage
from src.ui.pages.labeling_page import LabelingPage
from src.ui.pages.model_page import ModelPage
from src.ui.pages.result_center_page import ResultCenterPage
from src.ui.pages.review_queue_page import ReviewQueuePage
from src.ui.pages.sample_diagnosis_page import SampleDiagnosisPage
from src.ui.pages.settings_page import SettingsPage


class MainWindow(QMainWindow):
    """Main industrial-style application window."""

    def __init__(self, config: dict, db_manager):
        super().__init__()
        self.config = config
        self.db_manager = db_manager
        self.setWindowTitle(config["app"]["window_title"])
        self.resize(1500, 920)
        self._apply_styles()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)

        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        nav_container = QWidget()
        nav_container.setObjectName("navContainer")
        nav_layout = QVBoxLayout(nav_container)
        nav_layout.setContentsMargins(18, 18, 18, 18)
        nav_layout.setSpacing(12)

        title = QLabel("木地板分等系统")
        title.setObjectName("navTitle")
        subtitle = QLabel("MVP / 工业监控风格")
        subtitle.setObjectName("navSubtitle")
        nav_layout.addWidget(title)
        nav_layout.addWidget(subtitle)

        self.nav_list = QListWidget()
        self.nav_list.setObjectName("navList")
        self.nav_items = [
            ("总览主页", DashboardPage(config=self.config, db_manager=self.db_manager)),
            ("单样本诊断", SampleDiagnosisPage(config=self.config)),
            ("分级标注工作台", LabelingPage()),
            ("一体化结果中心", ResultCenterPage()),
            ("复核队列", ReviewQueuePage()),
            ("批次管理", BatchPage()),
            ("参数设置", SettingsPage(config=self.config)),
            ("模型管理", ModelPage(config=self.config)),
        ]

        self.content_stack = QStackedWidget()
        for label, page in self.nav_items:
            item = QListWidgetItem(label)
            item.setTextAlignment(Qt.AlignCenter)
            self.nav_list.addItem(item)
            self.content_stack.addWidget(page)

        nav_layout.addWidget(self.nav_list, 1)

        footer = QLabel(
            f"数据库: {Path(self.config['paths']['db_path']).name}\nMock 模型: {'开启' if self.config['analysis']['use_mock_models'] else '关闭'}"
        )
        footer.setObjectName("navFooter")
        nav_layout.addWidget(footer)

        main_layout.addWidget(nav_container, 0)
        main_layout.addWidget(self.content_stack, 1)

        self.nav_list.currentRowChanged.connect(self.content_stack.setCurrentIndex)
        self.nav_list.setCurrentRow(0)
        self.statusBar().showMessage("系统已启动，数据库与配置已初始化。")

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0f1720;
                color: #d8e2ef;
                font-family: "PingFang SC", "Microsoft YaHei", sans-serif;
                font-size: 13px;
            }
            #navContainer {
                background: #16212b;
                border-right: 1px solid #243443;
                min-width: 240px;
                max-width: 240px;
            }
            #navTitle {
                font-size: 20px;
                font-weight: 700;
                color: #f3f7fb;
            }
            #navSubtitle, #navFooter {
                color: #93a6ba;
            }
            #navList {
                border: none;
                outline: none;
                background: transparent;
            }
            QListWidget::item {
                border: 1px solid transparent;
                border-radius: 8px;
                margin: 4px 0;
                padding: 12px;
                background: #1b2a36;
            }
            QListWidget::item:selected {
                background: #22445a;
                border: 1px solid #3a7596;
                color: #ffffff;
            }
            QStatusBar {
                background: #111a23;
                color: #9cb3c7;
            }
            """
        )
