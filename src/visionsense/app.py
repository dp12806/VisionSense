"""
VisionSense Application - Application Entry

Initializes the PySide6 application, sets up the main window,
and manages the application lifecycle.
"""
import sys
import os
from pathlib import Path

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtCore import Qt

from visionsense.ui.context import AppContext
from visionsense.ui.main_window import MainWindow
from visionsense.utils.config_loader import ConfigManager
from visionsense.utils.logger import get_logger
from visionsense.storage.database import DatabaseManager

logger = get_logger(__name__)


class VisionSenseApp:
    """Main application wrapper for VisionSense."""

    def __init__(self, argv: list):
        """Initialize the VisionSense application.
        
        Args:
            argv: Command line arguments.
        """
        self.argv = argv
        self.app: QApplication = None
        self.main_window: MainWindow = None
        self.config = ConfigManager()
        self.db = None
        self.ctx = None

    def _setup_application(self) -> None:
        """Configure the QApplication instance."""
        self.app = QApplication(self.argv)
        self.app.setApplicationName("VisionSense")
        self.app.setApplicationVersion("1.0.0")
        self.app.setOrganizationName("VisionSense")

        # Set application-wide font
        font = QFont("Segoe UI", 10)
        self.app.setFont(font)

        # Set global stylesheet
        self._apply_stylesheet()

    def _apply_stylesheet(self) -> None:
        """Apply the global dark theme (see :mod:`visionsense.ui.theme`)."""
        from visionsense.ui.theme import stylesheet

        self.app.setStyleSheet(stylesheet())

    def _setup_database(self) -> None:
        """Open (and create if needed) the SQLite database."""
        self.db = DatabaseManager()
        logger.info("Database initialised at %s", self.config.database_path)

    def run(self) -> int:
        """Run the application and return the process exit code."""
        try:
            logger.info("Starting VisionSense...")
            self._setup_application()
            self._setup_database()
            self.ctx = AppContext(config=self.config, db=self.db)
            self.main_window = MainWindow(self.ctx)
            self.main_window.show()
            return self.app.exec()
        except Exception:  # noqa: BLE001
            logger.exception("Fatal application error")
            return 1
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        """Clean up resources on application exit."""
        logger.info("Shutting down VisionSense...")
        if self.main_window:
            self.main_window.cleanup()  # also closes camera, speech and the database
        logger.info("VisionSense shutdown complete")

