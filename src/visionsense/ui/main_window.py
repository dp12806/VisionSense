"""The VisionSense window: a single screen (the sign language detector).

There is no sidebar and no page switching.  The window only owns shutdown: closing it releases the camera,
speech engine and database.
"""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QWidget

from visionsense.ui.context import AppContext
from visionsense.ui.sign_language_studio import SignLanguageStudioPage
from visionsense.utils.logger import get_logger

logger = get_logger(__name__)


class MainWindow(QMainWindow):
    """Application window holding the one screen."""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        ctx.main_window = self
        self.setWindowTitle("VisionSense - Sign Language Detector")
        self.setMinimumSize(1000, 680)
        self.resize(1280, 820)
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        self.studio = SignLanguageStudioPage(ctx)
        lay.addWidget(self.studio)

    # -- hooks the screen calls (kept so it works inside any host window) ------
    def set_camera_status(self, active: bool, owner: str = "") -> None:
        self.setWindowTitle("VisionSense - Sign Language Detector" + ("   (camera on)" if active else ""))

    def refresh_model_status(self) -> None:
        """Nothing to refresh: model problems are shown on the screen itself."""

    # -- lifecycle ---------------------------------------------------------
    def cleanup(self) -> None:
        try:
            self.studio.cleanup()
        except Exception:  # noqa: BLE001
            logger.exception("screen cleanup failed")
        self.ctx.shutdown()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.cleanup()
        event.accept()
