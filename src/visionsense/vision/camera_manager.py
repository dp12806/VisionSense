"""Camera capture + hand detection worker, and the shared camera manager.

:class:`VisionWorker` is a ``QThread`` that owns the whole real-time loop -
``cv2.VideoCapture`` read, MediaPipe hand detection, landmark drawing, FPS and
latency measurement - so nothing heavy ever runs on the UI thread.

Frames are detected **un-mirrored** (identical to the offline dataset pipeline)
and the *displayed* image is mirrored afterwards, so the preview behaves like a
mirror while recognition stays consistent with training.

Back-pressure: the worker emits a new result only after the UI has called
:meth:`VisionWorker.ack` for the previous one, so a slow UI drops frames
instead of building an ever-growing queue.

:class:`CameraManager` enforces one owner at a time: a studio that wants the
camera calls :meth:`CameraManager.acquire`, which first stops whichever other
studio is using it.  The camera is released on page change, error and exit.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from visionsense.utils.logger import get_logger
from visionsense.vision.hand_detector import HandData, HandDetector
from visionsense.vision.visualization import draw_hand_landmarks

logger = get_logger(__name__)

_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
_MAX_READ_FAILURES = 30


@dataclass
class FrameResult:
    """One processed camera frame."""

    image: QImage                    # mirrored, annotated preview
    hands: List[HandData] = field(default_factory=list)
    fps: float = 0.0
    latency_ms: float = 0.0          # detection time for this frame
    timestamp: float = 0.0           # time.monotonic() at capture
    frame_size: Tuple[int, int] = (0, 0)
    pose: Optional[np.ndarray] = None  # (13, 3) upper-body pose of this frame (sign mode only)
    pose_found: bool = False


class VisionWorker(QThread):
    """Capture -> detect -> annotate loop in a background thread."""

    result_ready = Signal(object)    # FrameResult
    error_occurred = Signal(str)     # could not open / unrecoverable error
    camera_lost = Signal(str)        # device stopped delivering frames

    def __init__(
        self,
        camera_index: int = 0,
        resolution: Tuple[int, int] = (640, 480),
        max_hands: int = 2,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
        draw_landmarks: bool = True,
        parent=None,
        with_pose: bool = False,
    ) -> None:
        super().__init__(parent)
        self.with_pose = with_pose
        self.camera_index = camera_index
        self.resolution = resolution
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        self.draw_landmarks = draw_landmarks
        self._stop_flag = threading.Event()
        self._consumed = threading.Event()
        self._consumed.set()
        self._fps_times: Deque[float] = deque(maxlen=30)

    # -- called from the UI thread --------------------------------------
    def ack(self) -> None:
        """UI finished displaying the last result; allow the next one."""
        self._consumed.set()

    def request_stop(self) -> None:
        self._stop_flag.set()
        self._consumed.set()

    # -- worker thread --------------------------------------------------
    def run(self) -> None:  # noqa: D401 - Qt override
        cap = cv2.VideoCapture(self.camera_index, _BACKEND)
        if not cap.isOpened():
            cap.release()
            self.error_occurred.emit(
                f"Cannot open camera {self.camera_index}. It may be in use by another "
                "application, unplugged, or blocked by Windows camera privacy settings."
            )
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        try:
            detector = HandDetector(self.max_hands, self.detection_confidence,
                                    self.tracking_confidence, video_mode=True)
        except Exception as exc:  # noqa: BLE001
            cap.release()
            self.error_occurred.emit(f"Hand detector failed to start: {exc}")
            return

        pose_det = None
        if self.with_pose:
            try:
                from visionsense.vision.pose_detector import PoseDetector
                pose_det = PoseDetector(video_mode=True)
            except Exception as exc:  # noqa: BLE001
                cap.release()
                detector.close()
                self.error_occurred.emit(f"Pose detector failed to start: {exc}")
                return

        failures = 0
        try:
            while not self._stop_flag.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= _MAX_READ_FAILURES:
                        self.camera_lost.emit(f"Camera {self.camera_index} stopped delivering frames.")
                        break
                    time.sleep(0.01)
                    continue
                failures = 0
                t_cap = time.monotonic()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                try:
                    hands = detector.detect(rgb)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Detection error: %s", exc)
                    hands = []
                pose, pose_found = None, False
                if pose_det is not None:
                    try:
                        pose, pose_found = pose_det.detect(rgb)
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Pose detection error: %s", exc)
                latency = (time.perf_counter() - t0) * 1000.0

                self._fps_times.append(t_cap)
                fps = 0.0
                if len(self._fps_times) > 1:
                    span = self._fps_times[-1] - self._fps_times[0]
                    fps = (len(self._fps_times) - 1) / span if span > 0 else 0.0

                if not self._consumed.is_set():
                    continue                       # UI still busy: drop this frame
                if self.draw_landmarks:
                    for h in hands:
                        draw_hand_landmarks(frame, h)
                preview = cv2.flip(frame, 1)
                preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                h_, w_ = preview.shape[:2]
                img = QImage(preview.data, w_, h_, 3 * w_, QImage.Format.Format_RGB888).copy()
                self._consumed.clear()
                self.result_ready.emit(FrameResult(img, hands, fps, latency, t_cap, (w_, h_), pose, pose_found))
        finally:
            cap.release()
            detector.close()
            if pose_det is not None:
                pose_det.close()


class CameraManager:
    """Owns the single camera and arbitrates which page may use it."""

    def __init__(self) -> None:
        self._worker: Optional[VisionWorker] = None
        self._owner: Optional[str] = None
        self._release_cb: Optional[Callable[[], None]] = None

    # -- discovery ------------------------------------------------------
    @staticmethod
    def list_available_cameras(max_index: int = 4) -> List[int]:
        """Indices that open successfully (call only while the camera is idle)."""
        found: List[int] = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i, _BACKEND)
            if cap.isOpened():
                found.append(i)
            cap.release()
        return found

    # -- state ----------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    @property
    def owner(self) -> Optional[str]:
        return self._owner if self.is_running else None

    @property
    def worker(self) -> Optional[VisionWorker]:
        return self._worker

    # -- lifecycle ------------------------------------------------------
    def acquire(
        self,
        owner: str,
        on_forced_release: Optional[Callable[[], None]] = None,
        **worker_kwargs,
    ) -> VisionWorker:
        """Start the camera for *owner*, first stopping any other owner."""
        if self.is_running and self._owner != owner:
            logger.info("Camera taken from '%s' by '%s'", self._owner, owner)
            self.release(self._owner)
        elif self.is_running:
            return self._worker  # type: ignore[return-value]
        self._owner, self._release_cb = owner, on_forced_release
        self._worker = VisionWorker(**worker_kwargs)
        self._worker.start()
        return self._worker

    def release(self, owner: Optional[str] = None, timeout_ms: int = 4000) -> None:
        """Stop the camera.  With *owner* given, only if that owner holds it."""
        if self._worker is None or (owner is not None and owner != self._owner):
            return
        worker, cb = self._worker, self._release_cb
        self._worker, self._owner, self._release_cb = None, None, None
        worker.request_stop()
        if not worker.wait(timeout_ms):
            logger.warning("Camera worker did not stop in time; terminating")
            worker.terminate()
            worker.wait(1000)
        if cb:
            try:
                cb()
            except Exception:  # noqa: BLE001
                logger.exception("release callback failed")
