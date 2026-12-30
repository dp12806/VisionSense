"""
Configuration loader for VisionSense application.

Provides a thread-safe singleton ConfigManager that loads YAML configuration
files and supports dot-notation access, updates, and persistence.
"""

import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


# Resolve project root (3 levels up from this file: utils -> visionsense -> src -> project)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

# Default configuration values used as fallback when keys are missing
DEFAULT_CONFIG: Dict[str, Any] = {
    "app": {
        "name": "VisionSense",
        "version": "1.0.0",
        "description": "AI-Powered Hand Gesture Recognition Platform",
    },
    "camera": {
        "default_index": 0,
        "width": 640,
        "height": 480,
        "fps": 30,
    },
    "hand_detection": {
        "max_num_hands": 2,
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        "model_complexity": 1,
    },
    "recognition": {
        "confidence_threshold": 0.65,
        "stability_frames": 8,
        "duplicate_suppression_time": 1.5,
        "sequence_length": 30,
        "unknown_gesture_label": "Unknown",
    },
    "speech": {
        "engine": "sapi5",
        "rate": 150,
        "volume": 0.9,
    },
    "storage": {
        "database_path": "data/visionsense.db",
        "log_directory": "logs",
        "models_directory": "models",
        "reports_directory": "reports",
    },
    "training": {
        "static": {
            "test_size": 0.2,
            "validation_size": 0.1,
            "random_state": 42,
            "n_estimators": 200,
            "svm_kernel": "rbf",
            "mlp_hidden_layers": [128, 64],
            "mlp_max_iter": 500,
        },
        "dynamic": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.3,
            "patience": 15,
        },
    },
    "ui": {
        "theme": {
            "background": "#F7F8FA",
            "primary": "#635BDB",
            "secondary": "#E9E7FF",
            "text": "#202124",
            "text_secondary": "#5F6368",
            "success": "#249B70",
            "warning": "#E8A33A",
            "error": "#D94F55",
            "card": "#FFFFFF",
            "sidebar": "#2D2B55",
            "sidebar_text": "#FFFFFF",
            "border": "#E0E0E0",
        },
        "window": {
            "min_width": 1200,
            "min_height": 800,
        },
    },
}

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge *override* into a copy of *base*, returning the result.

    Args:
        base: The base dictionary with default values.
        override: The dictionary whose values take precedence.

    Returns:
        A new dictionary with merged values.
    """
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class ConfigManager:
    """Thread-safe singleton configuration manager.

    Loads settings from YAML files, provides dot-notation access to nested
    values, and supports runtime updates with optional persistence.

    Usage::

        config = ConfigManager()
        width = config.get("camera.width")        # 640
        config.set("camera.width", 1280)
        config.save()
    """

    _instance: Optional["ConfigManager"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "ConfigManager":
        """Create or return the singleton instance (double-checked locking)."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self) -> None:
        """Initialize the config manager (runs only once)."""
        if self._initialized:
            return

        self._rw_lock = threading.RLock()
        self._project_root: Path = PROJECT_ROOT
        self._settings_path: Path = self._project_root / "config" / "settings.yaml"

        self._settings: Dict[str, Any] = {}

        self._load_all()
        self._initialized = True

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    def _load_yaml(self, path: Path) -> Dict[str, Any]:
        """Load a YAML file and return its contents as a dictionary.

        Args:
            path: Absolute path to the YAML file.

        Returns:
            Parsed dictionary, or empty dict on failure.
        """
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
                    return data if isinstance(data, dict) else {}
        except (yaml.YAMLError, OSError) as exc:
            # Fall back to defaults silently; callers can check logs
            print(f"[ConfigManager] Warning: failed to load {path}: {exc}")
        return {}

    def _load_all(self) -> None:
        """Load the settings file, merging with defaults."""
        raw_settings = self._load_yaml(self._settings_path)

        self._settings = _deep_merge(DEFAULT_CONFIG, raw_settings)

    def reload(self) -> None:
        """Reload configuration from disk.

        Thread-safe: acquires the write lock before replacing internal state.
        """
        with self._rw_lock:
            self._load_all()

    # ------------------------------------------------------------------
    # Getters
    # ------------------------------------------------------------------

    def _traverse(self, data: Dict[str, Any], key: str) -> Any:
        """Walk *data* using dot-separated *key*.

        Args:
            data: The dictionary to traverse.
            key: Dot-separated path (e.g. ``"camera.width"``).

        Returns:
            The value at the path.

        Raises:
            KeyError: If any segment of the path is missing.
        """
        parts = key.split(".")
        current: Any = data
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                raise KeyError(f"Config key not found: {key!r}")
        return current

    def get(self, key: str, default: Any = None) -> Any:
        """Get a settings value using dot notation.

        Args:
            key: Dot-separated config path, e.g. ``"camera.width"``.
            default: Fallback returned when the key is missing.

        Returns:
            The configuration value or *default*.
        """
        with self._rw_lock:
            try:
                return self._traverse(self._settings, key)
            except KeyError:
                return default

    @property
    def settings(self) -> Dict[str, Any]:
        """Return a shallow copy of the full settings dictionary."""
        with self._rw_lock:
            return self._settings.copy()

    # ------------------------------------------------------------------
    # Setters
    # ------------------------------------------------------------------

    def set(self, key: str, value: Any) -> None:
        """Set a settings value using dot notation.

        Creates intermediate dictionaries as needed.

        Args:
            key: Dot-separated config path.
            value: The value to set.
        """
        with self._rw_lock:
            self._set_nested(self._settings, key, value)

    @staticmethod
    def _set_nested(data: Dict[str, Any], key: str, value: Any) -> None:
        """Set a nested value in *data* by dot-separated *key*.

        Args:
            data: The target dictionary.
            key: Dot-separated path.
            value: Value to assign.
        """
        parts = key.split(".")
        current = data
        for part in parts[:-1]:
            if part not in current or not isinstance(current[part], dict):
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist current settings back to the YAML file."""
        with self._rw_lock:
            self._save_yaml(self._settings_path, self._settings)

    def save_settings(self) -> None:
        """Persist only the settings file."""
        with self._rw_lock:
            self._save_yaml(self._settings_path, self._settings)

    @staticmethod
    def _save_yaml(path: Path, data: Dict[str, Any]) -> None:
        """Write *data* to a YAML file at *path*.

        Args:
            path: Destination file path.
            data: Dictionary to serialize.

        Raises:
            OSError: If the file cannot be written.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.dump(data, fh, default_flow_style=False, sort_keys=False, allow_unicode=True)

    # ------------------------------------------------------------------
    # Path resolution
    # ------------------------------------------------------------------

    def resolve_path(self, relative_path: str) -> Path:
        """Resolve a path relative to the project root.

        Args:
            relative_path: A forward-slash or OS-separated relative path.

        Returns:
            Absolute :class:`~pathlib.Path` resolved against the project root.
        """
        return (self._project_root / relative_path).resolve()

    @property
    def project_root(self) -> Path:
        """Return the project root directory."""
        return self._project_root

    @property
    def database_path(self) -> Path:
        """Return the absolute path to the SQLite database."""
        return self.resolve_path(self.get("storage.database_path", "data/visionsense.db"))

    @property
    def log_directory(self) -> Path:
        """Return the absolute path to the log directory."""
        return self.resolve_path(self.get("storage.log_directory", "logs"))

    @property
    def models_directory(self) -> Path:
        """Return the absolute path to the models directory."""
        return self.resolve_path(self.get("storage.models_directory", "models"))

    @property
    def reports_directory(self) -> Path:
        """Return the absolute path to the reports directory."""
        return self.resolve_path(self.get("storage.reports_directory", "reports"))

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"<ConfigManager settings_keys={list(self._settings.keys())}>"

    # ------------------------------------------------------------------
    # Class-level reset (useful for testing)
    # ------------------------------------------------------------------

    @classmethod
    def reset(cls) -> None:
        """Destroy the singleton instance so the next call re-initialises it.

        Intended **only** for unit tests.
        """
        with cls._lock:
            cls._instance = None
