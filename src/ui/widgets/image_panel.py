from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGroupBox, QLabel, QVBoxLayout

from src.core.utils.image_utils import numpy_to_qpixmap


class ImagePanel(QGroupBox):
    """Reusable image display area."""

    def __init__(self, title: str):
        super().__init__(title)
        self.label = QLabel("暂无图像")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumHeight(280)
        self.label.setStyleSheet(
            """
            QLabel {
                background: #121c25;
                border: 1px solid #2a3d4d;
                border-radius: 8px;
                color: #8ea3b8;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self.label)

    def set_numpy_image(self, image) -> None:
        pixmap = numpy_to_qpixmap(image)
        self.label.setPixmap(
            pixmap.scaled(
                self.label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )

    def resizeEvent(self, event) -> None:
        if self.label.pixmap() is not None:
            self.label.setPixmap(
                self.label.pixmap().scaled(
                    self.label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        super().resizeEvent(event)

    def set_placeholder_text(self, text: str) -> None:
        self.label.setPixmap(None)
        self.label.setText(text)
