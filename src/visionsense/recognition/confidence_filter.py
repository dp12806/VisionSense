"""
Confidence-based filtering module for VisionSense.

Provides a configurable filter that suppresses low-confidence predictions,
prevents duplicate outputs within a time window, and detects when no
meaningful gesture is present.
"""

import logging
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class ConfidenceFilter:
    """Filter gesture predictions based on confidence and timing rules.

    Args:
        confidence_threshold: Minimum confidence required to accept a
            prediction.  Defaults to ``0.65``.
        suppression_time: Minimum seconds between emitting the *same*
            prediction.  Defaults to ``1.5``.
        unknown_threshold: If the highest class probability falls below
            this value the gesture is treated as unknown.  Defaults to
            ``0.35``.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        suppression_time: float = 1.5,
        unknown_threshold: float = 0.35,
    ) -> None:
        self._confidence_threshold: float = confidence_threshold
        self._suppression_time: float = suppression_time
        self._unknown_threshold: float = unknown_threshold

        # Tracks the last time each prediction was emitted.
        self._last_emit_time: Dict[str, float] = {}

        # Cached status for external consumers.
        self._status: str = "No Detection"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def confidence_threshold(self) -> float:
        """The current confidence threshold."""
        return self._confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        """Set a new confidence threshold.

        Args:
            value: Must be between 0.0 and 1.0.

        Raises:
            ValueError: If *value* is outside the valid range.
        """
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Confidence threshold must be in [0.0, 1.0], got {value}"
            )
        self._confidence_threshold = value

    @property
    def suppression_time(self) -> float:
        """The current duplicate-suppression time in seconds."""
        return self._suppression_time

    @suppression_time.setter
    def suppression_time(self, value: float) -> None:
        """Set a new suppression time.

        Args:
            value: Non-negative number of seconds.

        Raises:
            ValueError: If *value* is negative.
        """
        if value < 0:
            raise ValueError(
                f"Suppression time must be >= 0, got {value}"
            )
        self._suppression_time = value

    # ------------------------------------------------------------------
    # Core filtering
    # ------------------------------------------------------------------

    def filter(
        self,
        prediction: str,
        confidence: float,
    ) -> Optional[str]:
        """Apply confidence and duplicate-suppression filtering.

        Args:
            prediction: The predicted gesture label.
            confidence: The associated confidence score (0.0–1.0).

        Returns:
            The *prediction* string if it passes all filters, or ``None``
            if it is suppressed.
        """
        # Unknown / low-signal detection
        if confidence < self._unknown_threshold:
            self._status = "No Detection"
            return None

        # Confidence gate
        if confidence < self._confidence_threshold:
            self._status = "Low Confidence"
            return None

        # Duplicate suppression
        now = time.monotonic()
        last_time = self._last_emit_time.get(prediction)
        if last_time is not None:
            elapsed = now - last_time
            if elapsed < self._suppression_time:
                # Still within the suppression window — swallow it.
                self._status = "High Confidence"
                return None

        # All checks passed — emit the prediction.
        self._last_emit_time[prediction] = now
        self._status = "High Confidence"
        logger.debug(
            "Accepted prediction '%s' (confidence=%.3f)", prediction, confidence
        )
        return prediction

    # ------------------------------------------------------------------
    # Bulk probability filtering
    # ------------------------------------------------------------------

    def filter_with_probabilities(
        self,
        class_probabilities: Dict[str, float],
    ) -> Optional[str]:
        """Filter using a full probability distribution over classes.

        Selects the class with the highest probability and applies
        :meth:`filter`.

        Args:
            class_probabilities: Mapping of class label → probability.

        Returns:
            The accepted label, or ``None`` if suppressed.
        """
        if not class_probabilities:
            self._status = "No Detection"
            return None

        best_label = max(class_probabilities, key=class_probabilities.get)  # type: ignore[arg-type]
        best_confidence = class_probabilities[best_label]
        return self.filter(best_label, best_confidence)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_status(self) -> str:
        """Return a human-readable confidence status string.

        Returns:
            One of ``"High Confidence"``, ``"Low Confidence"``, or
            ``"No Detection"``.
        """
        return self._status

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all suppression timers and reset status."""
        self._last_emit_time.clear()
        self._status = "No Detection"
        logger.debug("ConfidenceFilter reset.")
