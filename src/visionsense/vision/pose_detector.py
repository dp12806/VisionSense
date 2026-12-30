"""Upper-body pose detection (MediaPipe **Tasks** Pose Landmarker).

Isolated ISL signs are defined by *where* the hands are relative to the face and
torso (e.g. pointing at oneself vs. at another person), which hand landmarks
alone cannot express.  This module returns a small set of upper-body landmarks
that :func:`visionsense.vision.feature_extractor.pose_frame_features` turns into
body-relative hand features.  Only used by the sign-language pipeline.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POSE_MODEL = PROJECT_ROOT / "models" / "pose_landmarker_full.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)

#: BlazePose indices kept: nose, ears, mouth corners, shoulders, elbows, wrists, hips.
POSE_KEEP: Tuple[int, ...] = (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24)
N_POSE = len(POSE_KEEP)
L_SHOULDER, R_SHOULDER = POSE_KEEP.index(11), POSE_KEEP.index(12)


class PoseDetector:
    """Detect one person's upper-body landmarks per frame.

    ``detect`` returns ``(landmarks (N_POSE, 3) float32 [x, y, visibility], found)``
    in un-mirrored normalised image coordinates - the same convention as the hand
    landmarks.
    """

    def __init__(self, video_mode: bool = True, model_path: Optional[Path] = None) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        path = Path(model_path) if model_path else DEFAULT_POSE_MODEL
        if not path.exists():
            raise RuntimeError(
                f"Pose model not found at {path}. Download it from {POSE_MODEL_URL}."
            )
        self._video = video_mode
        mode = mp_vision.RunningMode.VIDEO if video_mode else mp_vision.RunningMode.IMAGE
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=mode, num_poses=1,
        )
        self._lm = mp_vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1
        self._t0 = time.monotonic()

    def detect(self, rgb: NDArray[np.uint8], timestamp_ms: Optional[int] = None
               ) -> Tuple[NDArray[np.float32], bool]:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video:
            ts = int((time.monotonic() - self._t0) * 1000) if timestamp_ms is None else int(timestamp_ms)
            ts = max(ts, self._last_ts + 1)       # timestamps must strictly increase
            self._last_ts = ts
            res = self._lm.detect_for_video(image, ts)
        else:
            res = self._lm.detect(image)
        out = np.zeros((N_POSE, 3), dtype=np.float32)
        if not res.pose_landmarks:
            return out, False
        pts = res.pose_landmarks[0]
        for i, k in enumerate(POSE_KEEP):
            out[i] = (pts[k].x, pts[k].y, getattr(pts[k], "visibility", 1.0) or 0.0)
        return out, True

    def close(self) -> None:
        if getattr(self, "_lm", None) is not None:
            self._lm.close()
            self._lm = None
