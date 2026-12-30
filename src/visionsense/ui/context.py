"""Application context shared by all UI pages.

Holds the long-lived services so pages never create their own camera,
database or speech engine:

* ``config``  - :class:`ConfigManager` (settings.yaml)
* ``db``      - SQLite :class:`DatabaseManager`
* ``camera``  - the single :class:`CameraManager` (one owner at a time)
* ``models``  - :class:`ModelManager` (trained-model discovery / loading)
* ``speech``  - lazily created :class:`TextToSpeech`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from visionsense.storage.database import DatabaseManager
from visionsense.training.model_manager import ModelManager
from visionsense.utils.config_loader import ConfigManager
from visionsense.utils.runtime_stats import RuntimeStats
from visionsense.vision.camera_manager import CameraManager


@dataclass
class AppContext:
    """Bundle of shared services."""

    config: ConfigManager
    db: DatabaseManager
    camera: CameraManager = field(default_factory=CameraManager)
    models: ModelManager = field(default_factory=ModelManager)
    runtime: RuntimeStats = field(default_factory=RuntimeStats)
    main_window: Any = None
    _speech: Any = None

    @property
    def speech(self):
        """The shared TTS engine (created on first use)."""
        if self._speech is None:
            from visionsense.speech.text_to_speech import TextToSpeech

            self._speech = TextToSpeech(
                rate=int(self.config.get("speech.rate", 150)),
                volume=float(self.config.get("speech.volume", 0.9)),
                voice_id=str(self.config.get("speech.voice_id", "") or ""),
            )
        return self._speech

    def camera_kwargs(self, max_hands: int = 2) -> Dict[str, Any]:
        """Keyword arguments for :class:`VisionWorker` from the current settings."""
        c = self.config
        return dict(
            camera_index=int(c.get("camera.default_index", 0)),
            resolution=(int(c.get("camera.width", 640)), int(c.get("camera.height", 480))),
            max_hands=max_hands,
            detection_confidence=float(c.get("hand_detection.min_detection_confidence", 0.5)),
            tracking_confidence=float(c.get("hand_detection.min_tracking_confidence", 0.5)),
        )

    def shutdown(self) -> None:
        """Release camera, speech and database (safe to call twice)."""
        self.camera.release()
        self.runtime.save()
        if self._speech is not None:
            self._speech.shutdown()
            self._speech = None
        try:
            self.db.close()
        except Exception:  # noqa: BLE001
            pass
