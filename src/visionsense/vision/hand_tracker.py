"""High-level hand tracking orchestrator for VisionSense.

Combines :class:`HandDetector`, :class:`LandmarkExtractor`,
:class:`TemporalFeatureExtractor`, and the visualisation helpers into a
single end-to-end processing pipeline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from visionsense.vision.feature_extractor import TemporalFeatureExtractor
from visionsense.vision.hand_detector import HandData, HandDetector
from visionsense.vision.landmark_extractor import LandmarkExtractor
from visionsense.vision.visualization import (
    draw_fps,
    draw_hand_bbox,
    draw_hand_landmarks,
    draw_info_overlay,
)


@dataclass
class TrackedHand:
    """Persistent state for a single tracked hand across frames.

    Attributes:
        hand_data: Latest detection result.
        features: Latest per-frame feature vector.
        temporal: Per-hand temporal feature buffer.
        first_seen: Monotonic timestamp when the hand was first detected.
        last_seen: Monotonic timestamp of the most recent detection.
        frame_count: Number of frames in which this hand has been seen.
    """

    hand_data: HandData
    features: NDArray[np.float64]
    temporal: TemporalFeatureExtractor = field(
        default_factory=lambda: TemporalFeatureExtractor(window_length=30)
    )
    first_seen: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    frame_count: int = 1


@dataclass
class TrackingResult:
    """Result of processing a single video frame.

    Attributes:
        annotated_frame: The frame with landmarks / overlays drawn.
        hands: Detected :class:`HandData` list.
        features: Per-hand feature vectors (same order as *hands*).
        temporal_features: Per-hand temporal sequence arrays, or ``None``
            when the buffer is not yet ready.
    """

    annotated_frame: NDArray[np.uint8]
    hands: List[HandData] = field(default_factory=list)
    features: List[NDArray[np.float64]] = field(default_factory=list)
    temporal_features: List[Optional[NDArray[np.float64]]] = field(
        default_factory=list
    )


class HandTracker:
    """End-to-end hand tracking pipeline.

    Args:
        max_num_hands: Maximum hands to detect.
        min_detection_confidence: MediaPipe detection threshold.
        min_tracking_confidence: MediaPipe tracking threshold.
        temporal_window: Length of the temporal feature buffer.
        draw_landmarks: Whether to annotate the frame with landmarks.
        draw_bbox: Whether to annotate the frame with bounding boxes.
        draw_overlay: Whether to show the info overlay.
        lost_timeout: Seconds after which an unseen hand is considered lost.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        temporal_window: int = 30,
        draw_landmarks: bool = True,
        draw_bbox: bool = True,
        draw_overlay: bool = True,
        lost_timeout: float = 0.5,
    ) -> None:
        self._detector = HandDetector(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmark_extractor = LandmarkExtractor()
        self._temporal_window = temporal_window

        self._draw_landmarks = draw_landmarks
        self._draw_bbox = draw_bbox
        self._draw_overlay = draw_overlay
        self._lost_timeout = lost_timeout

        # Persistent hand state, keyed by handedness ("Left" / "Right").
        self._tracked_hands: Dict[str, TrackedHand] = {}
        self._hands_detected: int = 0
        self._fps: float = 0.0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def hands_detected(self) -> int:
        """Number of hands detected in the most recent frame."""
        return self._hands_detected

    @property
    def is_tracking(self) -> bool:
        """``True`` if at least one hand is currently being tracked."""
        return self._hands_detected > 0

    @property
    def tracking_duration(self) -> Dict[str, float]:
        """Return per-hand tracking duration in seconds.

        Returns:
            A dict mapping ``"Left"`` / ``"Right"`` to the elapsed time
            since the hand was first detected.  Only includes currently
            tracked hands.
        """
        now = time.monotonic()
        return {
            key: now - th.first_seen
            for key, th in self._tracked_hands.items()
            if now - th.last_seen < self._lost_timeout
        }

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def process_frame(
        self,
        bgr_frame: NDArray[np.uint8],
        fps: float = 0.0,
    ) -> TrackingResult:
        """Run the full tracking pipeline on a single BGR frame.

        Args:
            bgr_frame: A ``(H, W, 3)`` NumPy array in BGR colour order.
            fps: Current FPS value (used for the overlay).

        Returns:
            A :class:`TrackingResult` with annotated frame and features.
        """
        self._fps = fps

        # 1. Convert BGR → RGB for MediaPipe.
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # 2. Detect hands.
        detected_hands: List[HandData] = self._detector.detect(rgb_frame)
        self._hands_detected = len(detected_hands)

        # 3. Extract features and update tracking state.
        per_hand_features: List[NDArray[np.float64]] = []
        per_hand_temporal: List[Optional[NDArray[np.float64]]] = []

        now = time.monotonic()
        seen_keys: set[str] = set()

        for hand in detected_hands:
            # Feature extraction.
            features = self._landmark_extractor.extract(hand)
            per_hand_features.append(features)

            key = hand.handedness
            seen_keys.add(key)

            # Update or create tracked hand entry.
            if key in self._tracked_hands:
                th = self._tracked_hands[key]
                th.hand_data = hand
                th.features = features
                th.last_seen = now
                th.frame_count += 1
            else:
                th = TrackedHand(
                    hand_data=hand,
                    features=features,
                    temporal=TemporalFeatureExtractor(
                        window_length=self._temporal_window,
                    ),
                    first_seen=now,
                    last_seen=now,
                    frame_count=1,
                )
                self._tracked_hands[key] = th

            # Feed temporal buffer.
            th.temporal.add_frame(features)
            if th.temporal.is_ready:
                per_hand_temporal.append(th.temporal.get_normalised_sequence())
            else:
                per_hand_temporal.append(None)

        # Prune hands that have been lost for too long.
        lost_keys = [
            k
            for k, th in self._tracked_hands.items()
            if k not in seen_keys and (now - th.last_seen) > self._lost_timeout
        ]
        for k in lost_keys:
            del self._tracked_hands[k]

        # 4. Annotate the frame.
        annotated = bgr_frame.copy()
        self._annotate(annotated, detected_hands, fps)

        return TrackingResult(
            annotated_frame=annotated,
            hands=detected_hands,
            features=per_hand_features,
            temporal_features=per_hand_temporal,
        )

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def _annotate(
        self,
        frame: NDArray[np.uint8],
        hands: List[HandData],
        fps: float,
    ) -> None:
        """Draw overlays on *frame* according to current settings."""
        for hand in hands:
            if self._draw_landmarks:
                draw_hand_landmarks(frame, hand)
            if self._draw_bbox:
                draw_hand_bbox(frame, hand)

        if self._draw_overlay:
            info_lines = [
                f"Hands: {len(hands)}",
            ]
            for hand in hands:
                info_lines.append(
                    f"  {hand.handedness} ({hand.confidence:.0%})"
                )
            durations = self.tracking_duration
            for key, dur in durations.items():
                info_lines.append(f"  {key} tracked: {dur:.1f}s")
            draw_info_overlay(frame, info_lines, position=(10, 50))

        if fps > 0:
            draw_fps(frame, fps)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all tracking state and temporal buffers."""
        self._tracked_hands.clear()
        self._hands_detected = 0

    def close(self) -> None:
        """Release detector resources."""
        self.reset()
        self._detector.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
