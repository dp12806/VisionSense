"""
Gesture prediction smoothing and stabilisation module for VisionSense.

Provides a rolling-window smoother that suppresses jittery predictions
and only emits a gesture label once it has been stable for a configurable
number of consecutive frames.
"""

import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class _PredictionEntry:
    """Internal record for a single prediction with its confidence."""

    label: str
    confidence: float


class GestureSmoother:
    """Rolling-window prediction smoother.

    Maintains a fixed-size window of the most recent predictions and
    applies a configurable smoothing strategy to determine the current
    stable gesture.

    Args:
        window_size: Number of recent predictions to keep.
        stability_threshold: Number of consecutive identical predictions
            required before a gesture is accepted as stable.
        method: Smoothing method — one of ``"majority_vote"``,
            ``"weighted_recent"``, or ``"confidence_weighted"``.
    """

    VALID_METHODS = {"majority_vote", "weighted_recent", "confidence_weighted"}

    def __init__(
        self,
        window_size: int = 15,
        stability_threshold: int = 8,
        method: str = "majority_vote",
    ) -> None:
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"Unknown smoothing method '{method}'. "
                f"Choose from: {sorted(self.VALID_METHODS)}"
            )

        self._window_size: int = window_size
        self._stability_threshold: int = stability_threshold
        self._method: str = method
        self._window: Deque[_PredictionEntry] = deque(maxlen=window_size)
        self._last_stable: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self, label: str, confidence: float = 1.0
    ) -> Optional[str]:
        """Add a new prediction and return the smoothed result.

        Args:
            label: Predicted gesture label for the current frame.
            confidence: Confidence score associated with the prediction.

        Returns:
            The smoothed gesture label if the prediction is deemed stable,
            or ``None`` when the window is still unstable.
        """
        self._window.append(_PredictionEntry(label=label, confidence=confidence))

        if len(self._window) < self._stability_threshold:
            return None

        smoothed = self._apply_method()

        if self._is_stable(smoothed):
            self._last_stable = smoothed
            return smoothed

        return None

    def reset(self) -> None:
        """Clear all buffered predictions and reset stability state."""
        self._window.clear()
        self._last_stable = None
        logger.debug("GestureSmoother reset.")

    @property
    def last_stable(self) -> Optional[str]:
        """The last gesture label that was accepted as stable."""
        return self._last_stable

    @property
    def current_window(self) -> List[str]:
        """Return a copy of the current prediction labels in the window."""
        return [entry.label for entry in self._window]

    # ------------------------------------------------------------------
    # Smoothing strategies
    # ------------------------------------------------------------------

    def _apply_method(self) -> str:
        """Dispatch to the configured smoothing method."""
        if self._method == "majority_vote":
            return self._majority_vote()
        elif self._method == "weighted_recent":
            return self._weighted_recent()
        elif self._method == "confidence_weighted":
            return self._confidence_weighted()
        # Fallback (should never happen after validation in __init__)
        return self._majority_vote()

    def _majority_vote(self) -> str:
        """Return the most common label in the window.

        Returns:
            Label with the highest count.
        """
        counts = Counter(entry.label for entry in self._window)
        return counts.most_common(1)[0][0]

    def _weighted_recent(self) -> str:
        """Weight predictions linearly so newer entries count more.

        The weight of entry *i* (0-indexed from oldest) is ``i + 1``.

        Returns:
            Label with the highest weighted score.
        """
        scores: dict[str, float] = {}
        entries = list(self._window)
        for i, entry in enumerate(entries):
            weight = float(i + 1)
            scores[entry.label] = scores.get(entry.label, 0.0) + weight
        return max(scores, key=scores.get)  # type: ignore[arg-type]

    def _confidence_weighted(self) -> str:
        """Weight predictions by their associated confidence scores.

        Returns:
            Label with the highest cumulative confidence.
        """
        scores: dict[str, float] = {}
        for entry in self._window:
            scores[entry.label] = (
                scores.get(entry.label, 0.0) + entry.confidence
            )
        return max(scores, key=scores.get)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Stability check
    # ------------------------------------------------------------------

    def _is_stable(self, candidate: str) -> bool:
        """Check if the last *stability_threshold* predictions all match *candidate*.

        Args:
            candidate: The label to check stability for.

        Returns:
            ``True`` if the candidate has been predicted for at least
            *stability_threshold* consecutive frames at the tail of the
            window.
        """
        recent = list(self._window)[-self._stability_threshold:]
        return all(entry.label == candidate for entry in recent)
