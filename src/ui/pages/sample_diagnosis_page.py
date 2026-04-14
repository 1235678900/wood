from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.utils.image_utils import read_image
from src.ui.widgets.image_panel import ImagePanel


class SampleDiagnosisPage(QWidget):
    """Single sample diagnosis skeleton."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.original_panel = ImagePanel("原图")
        self.mask_panel = ImagePanel("分割掩膜")
        self.result_labels: dict[str, QLabel] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(24, 24, 24, 24)
        root_layout.setSpacing(16)

        title = QLabel("单样本诊断")
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        root_layout.addWidget(title)

        top_actions = QHBoxLayout()
        load_button = QPushButton("读取单张图像")
        load_button.clicked.connect(self._open_image)
        top_actions.addWidget(load_button)
        top_actions.addStretch(1)
        root_layout.addLayout(top_actions)

        image_layout = QHBoxLayout()
        image_layout.addWidget(self.original_panel, 1)
        image_layout.addWidget(self.mask_panel, 1)
        root_layout.addLayout(image_layout, 1)

        form = QFormLayout()
        placeholders = {
            "样本编号": "-",
            "预测等级": "-",
            "置信度": "-",
            "心材比例 Rh": "-",
            "综合色差 E*": "-",
            "纹理对比度 Tc": "-",
            "人工标签": "-",
        }
        for key, value in placeholders.items():
            label = QLabel(value)
            self.result_labels[key] = label
            form.addRow(key, label)
        root_layout.addLayout(form)

    def _open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择板材图像",
            str(Path(self.config["paths"]["demo_image_dir"])),
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if not file_path:
            return

        image = read_image(file_path)
        self.original_panel.set_numpy_image(image)
        self.mask_panel.set_placeholder_text("Mock 分析与掩膜展示将在下一阶段接入。")
        self.result_labels["样本编号"].setText(Path(file_path).stem)
