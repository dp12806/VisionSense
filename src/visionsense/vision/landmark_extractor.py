"""Landmark feature extraction for hand gesture recognition.

Transforms raw :class:`~visionsense.vision.hand_detector.HandData` into a
flat, normalised feature vector suitable for machine-learning models.

Feature vector layout (per hand):
    * 21 × 3 normalised joint positions  (63)
    * 5 × 1 finger angles                 (5)
    * 10    fingertip-pair distances       (10)
    * 5     fingertip-to-wrist distances   (5)
    * 1     hand orientation angle         (1)
    * 1     handedness (0=Left, 1=Right)   (1)
    Total = 85 features
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from visionsense.vision.hand_detector import HandData, HandLandmark


# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

FINGERTIP_INDICES: List[int] = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

# Joints along each finger (base → tip) for angle calculation.
# We compute the angle at the *middle* joint of each triplet.
FINGER_JOINT_TRIPLETS: List[Tuple[int, int, int]] = [
    (1, 2, 3),    # Thumb: CMC → MCP → IP
    (5, 6, 7),    # Index: MCP → PIP → DIP
    (9, 10, 11),  # Middle
    (13, 14, 15), # Ring
    (17, 18, 19), # Pinky
]

MIDDLE_FINGER_MCP = 9  # used for orientation calculation

NUM_FEATURES: int = 85


class LandmarkExtractor:
    """Extract a fixed-size feature vector from :class:`HandData`.

    The landmarks are first translated so the wrist sits at the origin,
    then scaled so the maximum distance from the wrist is 1.0.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, hand: Optional[HandData]) -> NDArray[np.float64]:
        """Return a 1-D feature vector for *hand*.

        Args:
            hand: A :class:`HandData` instance, or ``None`` if no hand is
                detected.

        Returns:
            A ``(85,)`` float64 NumPy array.  All zeros when *hand* is
            ``None``.
        """
        if hand is None or len(hand.landmarks) != 21:
            return np.zeros(NUM_FEATURES, dtype=np.float64)

        # Convert landmarks to (21, 3) array.
        raw = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand.landmarks],
            dtype=np.float64,
        )

        normalised = self._normalise(raw)

        features: List[float] = []

        # 1. Normalised joint positions (63)
        features.extend(normalised.flatten().tolist())

        # 2. Finger angles (5)
        for a, b, c in FINGER_JOINT_TRIPLETS:
            features.append(self._angle_at(normalised, a, b, c))

        # 3. Fingertip-pair distances (10 pairs from 5 tips)
        tip_positions = normalised[FINGERTIP_INDICES]
        for i in range(len(FINGERTIP_INDICES)):
            for j in range(i + 1, len(FINGERTIP_INDICES)):
                dist = float(np.linalg.norm(tip_positions[i] - tip_positions[j]))
                features.append(dist)

        # 4. Fingertip-to-wrist distances (5)
        wrist_pos = normalised[WRIST]
        for tip_idx in FINGERTIP_INDICES:
            dist = float(np.linalg.norm(normalised[tip_idx] - wrist_pos))
            features.append(dist)

        # 5. Hand orientation angle (1)
        orientation = self._hand_orientation(normalised)
        features.append(orientation)

        # 6. Handedness as numeric (1)
        handedness_val = 1.0 if hand.handedness == "Right" else 0.0
        features.append(handedness_val)

        return np.array(features, dtype=np.float64)

    @staticmethod
    def get_feature_names() -> List[str]:
        """Return human-readable labels for each element in the feature vector.

        Returns:
            A list of 85 strings.
        """
        names: List[str] = []

        joint_labels = [
            "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
            "index_mcp", "index_pip", "index_dip", "index_tip",
            "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
            "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
            "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
        ]

        # 1. Joint positions
        for jl in joint_labels:
            for axis in ("x", "y", "z"):
                names.append(f"{jl}_{axis}")

        # 2. Finger angles
        finger_names = ["thumb", "index", "middle", "ring", "pinky"]
        for fn in finger_names:
            names.append(f"{fn}_angle")

        # 3. Fingertip-pair distances
        tip_names = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]
        for i in range(len(tip_names)):
            for j in range(i + 1, len(tip_names)):
                names.append(f"dist_{tip_names[i]}_{tip_names[j]}")

        # 4. Fingertip-to-wrist distances
        for tn in tip_names:
            names.append(f"dist_{tn}_wrist")

        # 5 & 6
        names.append("hand_orientation")
        names.append("handedness")

        return names

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(landmarks: NDArray[np.float64]) -> NDArray[np.float64]:
        """Translate to wrist-origin and scale by max distance from wrist.

        Args:
            landmarks: ``(21, 3)`` array.

        Returns:
            A ``(21, 3)`` normalised array.
        """
        wrist = landmarks[WRIST].copy()
        centred = landmarks - wrist

        max_dist = float(np.max(np.linalg.norm(centred, axis=1)))
        if max_dist < 1e-8:
            return centred  # degenerate case – hand is a point

        return centred / max_dist

    @staticmethod
    def _angle_at(
        pts: NDArray[np.float64], a: int, b: int, c: int
    ) -> float:
        """Compute the angle (radians) at point *b* formed by a→b→c.

        Args:
            pts: ``(N, 3)`` array of joint positions.
            a: Index of the first point.
            b: Index of the vertex.
            c: Index of the third point.

        Returns:
            Angle in radians ∈ [0, π].
        """
        ba = pts[a] - pts[b]
        bc = pts[c] - pts[b]

        cos_angle = np.dot(ba, bc) / (
            np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
        )
        cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
        return math.acos(cos_angle)

    @staticmethod
    def _hand_orientation(pts: NDArray[np.float64]) -> float:
        """Return the angle (radians) of the wrist→middle-finger-MCP line.

        The angle is measured counter-clockwise from the positive x-axis
        in the image plane (x–y).

        Args:
            pts: ``(21, 3)`` normalised joint positions.

        Returns:
            Angle in radians ∈ (-π, π].
        """
        dx = pts[MIDDLE_FINGER_MCP][0] - pts[WRIST][0]
        dy = pts[MIDDLE_FINGER_MCP][1] - pts[WRIST][1]
        return math.atan2(dy, dx)


# ======================================================================
# Two-hand, sequence-oriented features
# ======================================================================
#
# Dynamic (video) recognition works on a per-frame vector that covers *both*
# hands in fixed slots so a missing hand never shifts the other hand's
# features.  The same vectorised code is used offline (dataset landmarks) and
# live, which guarantees training / serving parity.
#
# Per hand slot (SEQ_HAND_DIM = 67):
#   63  wrist-centred, scale-normalised joint coordinates
#    2  wrist position in the image (x, y in [0, 1]) - carries sign location
#    1  hand scale (wrist -> middle-MCP length in image units; distance proxy)
#    1  presence flag (1 = detected, 0 = missing; all other values are 0)
# Frame vector = [slot 0 (Left) | slot 1 (Right)] = 134 values.

SEQ_HAND_DIM: int = 67
SEQ_FRAME_DIM: int = 2 * SEQ_HAND_DIM
LEFT_SLOT, RIGHT_SLOT = 0, 1


def assign_slots(hands: List[HandData]) -> List[Optional[HandData]]:
    """Place up to two detected hands in ``[left_slot, right_slot]``.

    Handedness labels decide the slot.  If both hands carry the same label
    (a classifier glitch) they are ordered by wrist x-coordinate instead so no
    hand is ever dropped.
    """
    slots: List[Optional[HandData]] = [None, None]
    valid = [h for h in hands if len(h.landmarks) == 21][:2]
    if not valid:
        return slots
    if len(valid) == 1:
        slots[RIGHT_SLOT if valid[0].handedness == "Right" else LEFT_SLOT] = valid[0]
        return slots
    a, b = valid
    if a.handedness != b.handedness:
        left, right = (a, b) if a.handedness == "Left" else (b, a)
    else:
        left, right = sorted(valid, key=lambda h: h.landmarks[WRIST].x)
    slots[LEFT_SLOT], slots[RIGHT_SLOT] = left, right
    return slots


def hands_to_raw(slots: List[Optional[HandData]]) -> Tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Convert slots to ``raw (2, 21, 3)`` landmarks and ``present (2,)`` flags."""
    raw = np.zeros((2, 21, 3), dtype=np.float32)
    present = np.zeros(2, dtype=bool)
    for i, hand in enumerate(slots):
        if hand is not None and len(hand.landmarks) == 21:
            raw[i] = [[lm.x, lm.y, lm.z] for lm in hand.landmarks]
            present[i] = True
    return raw, present


def sequence_frame_features(
    raw: NDArray[np.floating], present: NDArray[np.bool_]
) -> NDArray[np.float32]:
    """Vectorised per-frame features for sequence models.

    Args:
        raw: ``(T, 2, 21, 3)`` normalised image landmarks (slot-ordered).
        present: ``(T, 2)`` boolean presence flags.

    Returns:
        ``(T, 134)`` float32 array (see the layout comment above).  Frames /
        slots where the hand is missing are all-zero.
    """
    raw = np.asarray(raw, dtype=np.float32)
    present = np.asarray(present, dtype=bool)
    if raw.ndim != 4 or raw.shape[1:] != (2, 21, 3):
        raise ValueError(f"raw must be (T, 2, 21, 3), got {raw.shape}")
    T = raw.shape[0]
    out = np.zeros((T, 2, SEQ_HAND_DIM), dtype=np.float32)

    wrist = raw[:, :, WRIST, :]                                   # (T, 2, 3)
    centred = raw - wrist[:, :, None, :]                          # (T, 2, 21, 3)
    max_dist = np.linalg.norm(centred, axis=-1).max(axis=-1)      # (T, 2)
    safe = np.where(max_dist < 1e-8, 1.0, max_dist)
    normalised = centred / safe[:, :, None, None]
    palm = np.linalg.norm(raw[:, :, MIDDLE_FINGER_MCP, :] - wrist, axis=-1)

    out[:, :, :63] = normalised.reshape(T, 2, 63)
    out[:, :, 63:65] = wrist[:, :, :2]
    out[:, :, 65] = palm
    out[:, :, 66] = 1.0
    out *= present[:, :, None]
    return out.reshape(T, SEQ_FRAME_DIM)


class FrameFeatureBuilder:
    """Live helper: detected hands -> one ``(134,)`` sequence-frame vector."""

    def __call__(self, hands: List[HandData]) -> NDArray[np.float32]:
        raw, present = hands_to_raw(assign_slots(hands))
        return sequence_frame_features(raw[None], present[None])[0]


# ======================================================================
# Static (single-frame) hand-pose features
# ======================================================================

STATIC_FEATURE_DIM: int = 2 * NUM_FEATURES  # one 85-value block per hand slot


def static_frame_features(
    slots: List[Optional[HandData]], extractor: Optional[LandmarkExtractor] = None
) -> NDArray[np.float32]:
    """Pose features for both hand slots -> ``(170,)``; a missing hand is zeros."""
    extractor = extractor or LandmarkExtractor()
    parts = []
    for hand in slots:
        parts.append(extractor.extract(hand))
    return np.concatenate(parts).astype(np.float32)


def raw_to_hand(landmarks: NDArray[np.floating], slot: int) -> HandData:
    """Rebuild a :class:`HandData` from a ``(21, 3)`` array (offline pipeline)."""
    return HandData(
        landmarks=[HandLandmark(float(x), float(y), float(z)) for x, y, z in landmarks],
        handedness="Right" if slot == RIGHT_SLOT else "Left",
        confidence=1.0,
    )
