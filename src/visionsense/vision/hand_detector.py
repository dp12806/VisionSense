"""Hand detection using the MediaPipe **Tasks** Hand Landmarker.

Wraps ``mediapipe.tasks.python.vision.HandLandmarker`` and returns structured
:class:`HandData` objects with 21 landmarks, handedness, and (when available)
world landmarks.  The legacy ``mediapipe.solutions`` API is intentionally not
used.

The landmarker needs a ``hand_landmarker.task`` model bundle.  It is looked up
in ``models/`` and downloaded once from Google's public MediaPipe model bucket
if absent (this is the only network access the vision engine ever performs; all
inference is local).
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray

from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


# ======================================================================
# Data classes
# ======================================================================

@dataclass
class HandLandmark:
    """A single hand landmark in normalised image coordinates.

    Attributes:
        x: Horizontal position, normalised to ``[0, 1]``.
        y: Vertical position, normalised to ``[0, 1]``.
        z: Depth estimate (smaller = closer to camera).
    """

    x: float
    y: float
    z: float


@dataclass
class HandData:
    """Detection result for a single hand.

    Attributes:
        landmarks: The 21 hand landmarks in normalised image coordinates.
        handedness: ``"Left"`` or ``"Right"`` **as seen in the (un-mirrored)
            input image**, i.e. already corrected for MediaPipe's selfie
            convention by the caller if the frame was flipped.
        world_landmarks: The 21 landmarks in real-world 3-D coordinates
            (metres, wrist-relative), or ``None`` if unavailable.
        confidence: Classification confidence for the handedness label.
    """

    landmarks: List[HandLandmark] = field(default_factory=list)
    handedness: str = "Unknown"
    world_landmarks: Optional[List[HandLandmark]] = None
    confidence: float = 0.0


def ensure_model(path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Return the path to the Hand Landmarker model, downloading if missing.

    Raises:
        RuntimeError: If the model is absent and cannot be downloaded.
    """
    path = Path(path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading hand_landmarker.task to %s", path)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)  # noqa: S310 - fixed https URL
        tmp.replace(path)
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Hand Landmarker model not found at {path} and download failed "
            f"({exc}). Download it manually from {MODEL_URL}."
        ) from exc
    return path


# ======================================================================
# Detector
# ======================================================================

class HandDetector:
    """Detect hands in RGB frames using the MediaPipe Hand Landmarker.

    Args:
        max_num_hands: Maximum number of hands to detect (1 or 2).
        min_detection_confidence: Minimum confidence for palm detection.
        min_tracking_confidence: Minimum confidence for landmark tracking.
        video_mode: ``True`` (default) for a continuous stream - enables
            inter-frame tracking and needs monotonically increasing
            timestamps.  ``False`` treats every frame as an independent image.
        model_path: Path to ``hand_landmarker.task``.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        video_mode: bool = True,
        model_path: Optional[Path] = None,
    ) -> None:
        self._max_num_hands = max_num_hands
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._video_mode = video_mode
        self._model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._landmarker: Optional[object] = None
        self._t0 = time.monotonic()
        self._last_ts_ms = -1
        self._initialise()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _initialise(self) -> None:
        """Create (or recreate) the underlying landmarker."""
        self.close()
        from mediapipe.tasks import python as mp_python  # lazy: keeps data classes light
        from mediapipe.tasks.python import vision as mp_vision

        model = ensure_model(self._model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=(
                mp_vision.RunningMode.VIDEO
                if self._video_mode
                else mp_vision.RunningMode.IMAGE
            ),
            num_hands=self._max_num_hands,
            min_hand_detection_confidence=self._min_detection_confidence,
            min_hand_presence_confidence=self._min_detection_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts_ms = -1

    def close(self) -> None:
        """Release MediaPipe resources (idempotent)."""
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            try:
                landmarker.close()
            finally:
                self._landmarker = None

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(
        self,
        rgb_frame: NDArray[np.uint8],
        timestamp_ms: Optional[int] = None,
    ) -> List[HandData]:
        """Run hand detection / tracking on an RGB frame.

        Args:
            rgb_frame: A ``(H, W, 3)`` uint8 array in **RGB** order.
            timestamp_ms: Frame timestamp for video mode.  Defaults to the
                wall-clock time since the detector was created.  Forced to be
                strictly increasing, as MediaPipe requires.

        Returns:
            One :class:`HandData` per detected hand (empty if none).

        Raises:
            RuntimeError: If the detector has been closed.
        """
        if self._landmarker is None:
            raise RuntimeError("HandDetector has been closed. Create a new instance.")

        import mediapipe as mp

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        if self._video_mode:
            if timestamp_ms is None:
                timestamp_ms = int((time.monotonic() - self._t0) * 1000)
            timestamp_ms = max(int(timestamp_ms), self._last_ts_ms + 1)
            self._last_ts_ms = timestamp_ms
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        else:
            result = self._landmarker.detect(image)

        return self._to_hand_data(result)

    @staticmethod
    def _to_hand_data(result: object) -> List[HandData]:
        hands: List[HandData] = []
        for idx, lms in enumerate(result.hand_landmarks):
            landmarks = [HandLandmark(lm.x, lm.y, lm.z) for lm in lms]

            label, score = "Unknown", 0.0
            if idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                label, score = cat.category_name, float(cat.score)

            world: Optional[List[HandLandmark]] = None
            if idx < len(result.hand_world_landmarks):
                world = [
                    HandLandmark(w.x, w.y, w.z) for w in result.hand_world_landmarks[idx]
                ]

            hands.append(
                HandData(
                    landmarks=landmarks,
                    handedness=label,
                    world_landmarks=world,
                    confidence=score,
                )
            )
        return hands

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def update_config(
        self,
        *,
        max_num_hands: Optional[int] = None,
        min_detection_confidence: Optional[float] = None,
        min_tracking_confidence: Optional[float] = None,
    ) -> None:
        """Update parameters and re-create the landmarker."""
        if max_num_hands is not None:
            self._max_num_hands = max_num_hands
        if min_detection_confidence is not None:
            self._min_detection_confidence = min_detection_confidence
        if min_tracking_confidence is not None:
            self._min_tracking_confidence = min_tracking_confidence
        self._initialise()
