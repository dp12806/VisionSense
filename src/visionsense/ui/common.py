"""Small reusable widgets for the VisionSense window (styled by :mod:`visionsense.ui.theme`)."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from visionsense.ui.theme import (  # noqa: F401  (re-exported colours)
    ACCENT, BG, BORDER, ERROR, MUTED, PANEL, PANEL_2, PRIMARY, READY_BG, SUCCESS, TEXT, WARN_BG, WARNING,
)

CARD, SECONDARY = PANEL, PANEL_2


def button(text: str, kind: str = "primary", enabled: bool = True) -> QPushButton:
    """A styled push button; *kind* is primary | secondary | danger | success | chip | seg."""
    b = QPushButton(text)
    b.setObjectName({"primary": "primaryBtn", "secondary": "secondaryBtn", "danger": "dangerBtn",
                     "success": "successBtn", "chip": "chipBtn", "seg": "segBtn"}[kind])
    b.setCursor(Qt.PointingHandCursor)
    b.setEnabled(enabled)
    if kind == "seg":
        b.setCheckable(True)
    return b


def card(title: Optional[str] = None) -> tuple[QFrame, QVBoxLayout]:
    """A rounded panel; returns ``(frame, layout)``."""
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    if title:
        t = QLabel(title.upper())
        t.setObjectName("cardTitle")
        lay.addWidget(t)
    return f, lay


class VideoLabel(QLabel):
    """Aspect-preserving camera display that shrinks with the window."""

    def __init__(self, placeholder: str = "Camera off") -> None:
        super().__init__(placeholder)
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 315)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            f"background:#EDE7DE; color:{MUTED}; border:1px solid {BORDER}; border-radius:18px; font-size:16px;")

    def show_image(self, img: QImage) -> None:
        pix = QPixmap.fromImage(img).scaled(self.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
        self.setPixmap(pix)

    def clear_video(self, text: Optional[str] = None) -> None:
        self.clear()
        self.setText(text or self._placeholder)


def hrow(*widgets, spacing: int = 8) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    for w in widgets:
        if w is None:
            lay.addStretch()
        else:
            lay.addWidget(w)
    return lay
