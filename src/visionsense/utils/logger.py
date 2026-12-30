"""
Logging utility for VisionSense application.

Provides coloured console output (ANSI codes) and rotating file logs.
Use :func:`get_logger` to obtain a named logger in any module.
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# ANSI colour codes (supported on Windows 10+ when VT processing is enabled)
# ---------------------------------------------------------------------------
_RESET = "\033[0m"
_GREY = "\033[38;5;245m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_BOLD_RED = "\033[1;31m"

_LEVEL_COLOURS = {
    logging.DEBUG: _GREY,
    logging.INFO: _GREEN,
    logging.WARNING: _YELLOW,
    logging.ERROR: _RED,
    logging.CRITICAL: _BOLD_RED,
}

# Default log format
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _enable_windows_ansi() -> None:
    """Enable ANSI / VT100 escape-sequence processing on Windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # STD_OUTPUT_HANDLE = -11
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        kernel32.GetConsoleMode(handle, ctypes.byref(mode))
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass  # silently fall back – colours just won't display


# Call once on import
_enable_windows_ansi()


# ---------------------------------------------------------------------------
# Custom coloured formatter
# ---------------------------------------------------------------------------

class _ColouredFormatter(logging.Formatter):
    """Formatter that wraps the level name in ANSI colour codes."""

    def __init__(
        self,
        fmt: str = _LOG_FORMAT,
        datefmt: str = _DATE_FORMAT,
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record with colour applied to the level name.

        Args:
            record: The log record to format.

        Returns:
            The formatted, colour-coded string.
        """
        colour = _LEVEL_COLOURS.get(record.levelno, _RESET)
        original_levelname = record.levelname
        record.levelname = f"{colour}{record.levelname}{_RESET}"
        formatted = super().format(record)
        record.levelname = original_levelname  # restore for other handlers
        return formatted


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_configured_loggers: dict[str, logging.Logger] = {}
_setup_lock = __import__("threading").Lock()

# Will be resolved lazily so the config_loader import is optional at module
# level (avoids circular-import issues).
_log_directory: Optional[Path] = None


def _resolve_log_directory() -> Path:
    """Determine the log directory, preferring the value from ConfigManager.

    Falls back to ``<project_root>/logs`` when the config loader is not
    available or not yet initialised.

    Returns:
        Absolute path to the log directory.
    """
    global _log_directory
    if _log_directory is not None:
        return _log_directory

    try:
        from visionsense.utils.config_loader import ConfigManager
        config = ConfigManager()
        _log_directory = config.log_directory
    except Exception:
        # Fallback: 3 levels up from this file → project root, then /logs
        _log_directory = Path(__file__).resolve().parents[3] / "logs"

    _log_directory.mkdir(parents=True, exist_ok=True)
    return _log_directory


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_logger(
    name: str,
    *,
    level: int = logging.DEBUG,
    log_to_file: bool = True,
    max_bytes: int = 5 * 1024 * 1024,  # 5 MB per file
    backup_count: int = 5,
) -> logging.Logger:
    """Create (or retrieve) a configured logger.

    The logger is equipped with:

    * A **console handler** that prints colour-coded messages to *stderr*.
    * An optional **rotating file handler** that writes to the project's
      ``logs/`` directory.

    Subsequent calls with the same *name* return the previously configured
    logger instance.

    Args:
        name: Logger name – typically ``__name__`` of the calling module.
        level: Minimum severity level for the logger itself.
        log_to_file: Whether to add a rotating-file handler.
        max_bytes: Maximum size per log file before rotation.
        backup_count: Number of rotated backup files to keep.

    Returns:
        A fully configured :class:`logging.Logger`.
    """
    with _setup_lock:
        if name in _configured_loggers:
            return _configured_loggers[name]

        logger = logging.getLogger(name)
        logger.setLevel(level)
        # Prevent duplicate handlers if the logging hierarchy already has one
        logger.propagate = False

        # ---- Console handler ------------------------------------------------
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(_ColouredFormatter())
        logger.addHandler(console_handler)

        # ---- File handler (rotating) ----------------------------------------
        if log_to_file:
            try:
                log_dir = _resolve_log_directory()
                log_file = log_dir / "visionsense.log"

                file_handler = RotatingFileHandler(
                    filename=str(log_file),
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding="utf-8",
                )
                file_handler.setLevel(logging.DEBUG)
                file_handler.setFormatter(
                    logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
                )
                logger.addHandler(file_handler)
            except OSError as exc:
                # If we can't write to the log directory, just warn on console
                logger.warning("Could not set up file logging: %s", exc)

        _configured_loggers[name] = logger
        return logger
