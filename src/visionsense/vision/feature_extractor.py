"""Temporal feature extraction for dynamic gesture recognition.

Maintains a sliding window of per-frame landmark features and produces
normalised sequences, displacement trajectories, and velocity features
for sequence-based classifiers (e.g. LSTM / Transformer).
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from numpy.typing import NDArray


class TemporalFeatureExtractor:
    """Buffer per-frame feature vectors and emit fixed-length sequences.

    Args:
        window_length: Number of frames in the sliding window (default 30).
        min_frames: Minimum frames needed before :attr:`is_ready` is
            ``True``.  Defaults to *window_length* (i.e. the buffer must
            be full).
    """

    def __init__(
        self,
        window_length: int = 30,
        min_frames: Optional[int] = None,
    ) -> None:
        if window_length < 2:
            raise ValueError("window_length must be >= 2")

        self._window_length = window_length
        self._min_frames = min_frames if min_frames is not None else window_length
        self._buffer: deque[NDArray[np.float64]] = deque(maxlen=window_length)
        self._feature_dim: Optional[int] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def window_length(self) -> int:
        """Return the configured sliding-window size."""
        return self._window_length

    @property
    def is_ready(self) -> bool:
        """Return ``True`` when enough frames have been accumulated."""
        return len(self._buffer) >= self._min_frames

    @property
    def current_length(self) -> int:
        """Return how many frames are currently in the buffer."""
        return len(self._buffer)

    @property
    def feature_dim(self) -> Optional[int]:
        """Return the dimensionality of a single frame's feature vector."""
        return self._feature_dim

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def add_frame(self, features: NDArray[np.float64]) -> None:
        """Append a feature vector for the current frame.

        Args:
            features: 1-D float64 array of per-frame features.

        Raises:
            ValueError: If the dimensionality changes after the first call.
        """
        features = np.asarray(features, dtype=np.float64).ravel()

        if self._feature_dim is None:
            self._feature_dim = features.shape[0]
        elif features.shape[0] != self._feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected {self._feature_dim}, "
                f"got {features.shape[0]}"
            )

        self._buffer.append(features)

    def get_sequence(self, pad: bool = True) -> NDArray[np.float64]:
        """Return the buffered frames as a 2-D array.

        Args:
            pad: If ``True`` and the buffer is shorter than
                *window_length*, pad the beginning by repeating the
                first frame.

        Returns:
            A ``(window_length, feature_dim)`` array.

        Raises:
            RuntimeError: If the buffer is empty.
        """
        if len(self._buffer) == 0:
            raise RuntimeError("Buffer is empty – call add_frame() first.")

        seq = np.array(list(self._buffer), dtype=np.float64)  # (T, D)

        if pad and seq.shape[0] < self._window_length:
            pad_count = self._window_length - seq.shape[0]
            padding = np.tile(seq[0], (pad_count, 1))
            seq = np.vstack([padding, seq])

        return seq

    def get_normalised_sequence(self, pad: bool = True) -> NDArray[np.float64]:
        """Return a z-score normalised sequence.

        Each feature column is independently normalised to zero mean and
        unit variance over the window.  Constant features are left at
        zero.

        Args:
            pad: Passed through to :meth:`get_sequence`.

        Returns:
            A ``(window_length, feature_dim)`` array.
        """
        seq = self.get_sequence(pad=pad)
        mean = seq.mean(axis=0)
        std = seq.std(axis=0)
        std[std < 1e-8] = 1.0  # avoid division by zero for constant cols
        return (seq - mean) / std

    def get_displacement(self, pad: bool = True) -> NDArray[np.float64]:
        """Return displacement (delta) vectors between consecutive frames.

        Args:
            pad: Passed through to :meth:`get_sequence`.

        Returns:
            A ``(window_length - 1, feature_dim)`` array where each row
            is ``frame[t+1] - frame[t]``.
        """
        seq = self.get_sequence(pad=pad)
        return np.diff(seq, axis=0)

    def get_velocity(self, pad: bool = True, dt: float = 1.0) -> NDArray[np.float64]:
        """Return velocity features (displacement / Δt).

        Args:
            pad: Passed through to :meth:`get_sequence`.
            dt: Time step between frames (defaults to 1.0 for per-frame
                rate-of-change).

        Returns:
            A ``(window_length - 1, feature_dim)`` array.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        return self.get_displacement(pad=pad) / dt

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the internal buffer and feature dimension."""
        self._buffer.clear()
        self._feature_dim = None

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return (
            f"TemporalFeatureExtractor(window_length={self._window_length}, "
            f"current_length={len(self._buffer)}, "
            f"feature_dim={self._feature_dim})"
        )


# ======================================================================
# Sequence utilities shared by offline training and live inference
# ======================================================================
from typing import Tuple  # noqa: E402

from visionsense.vision.landmark_extractor import (  # noqa: E402
    SEQ_FRAME_DIM,
    SEQ_HAND_DIM,
    sequence_frame_features,
)

#: Motion channels appended to each frame: wrist velocity (x, y) of both hand
#: slots (4) and the left-to-right wrist vector (2).
MOTION_DIM: int = 6
SEQ_FEATURE_DIM: int = SEQ_FRAME_DIM + MOTION_DIM


def active_segment(
    present: NDArray[np.bool_], max_gap: int = 5, min_len: int = 4
) -> Tuple[int, int]:
    """Return ``(start, end)`` (end exclusive) of the span containing the sign.

    A hand is *active* in a frame when either slot is present.  Short dropouts
    (``<= max_gap`` frames) are bridged; the longest resulting run wins, which
    discards a stray one-frame detection at the start or end of a clip.

    Returns ``(0, 0)`` when no hand is ever seen.
    """
    any_hand = np.asarray(present, dtype=bool).any(axis=1)
    idx = np.flatnonzero(any_hand)
    if idx.size == 0:
        return 0, 0
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    best = max(runs, key=lambda r: int(any_hand[r[0]:r[1]].sum()))
    return (int(best[0]), int(best[1])) if best[1] - best[0] >= min_len else (0, 0)


def fill_gaps(
    raw: NDArray[np.floating], present: NDArray[np.bool_], max_gap: int = 5
) -> Tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Linearly interpolate landmarks across short per-hand dropouts."""
    raw = np.array(raw, dtype=np.float32, copy=True)
    present = np.array(present, dtype=bool, copy=True)
    T = raw.shape[0]
    for h in range(raw.shape[1]):
        idx = np.flatnonzero(present[:, h])
        if idx.size < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = (np.arange(a + 1, b) - a) / (b - a)
                raw[a + 1:b, h] = (1 - w)[:, None, None] * raw[a, h] + w[:, None, None] * raw[b, h]
                present[a + 1:b, h] = True
    return raw, present


def resample_sequence(seq: NDArray[np.floating], length: int) -> NDArray[np.float32]:
    """Resample ``(T, D)`` to ``(length, D)`` by linear interpolation in time."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.shape[0] == 0:
        raise ValueError("cannot resample an empty sequence")
    if seq.shape[0] == 1:
        return np.repeat(seq, length, axis=0)
    src = np.linspace(0.0, 1.0, seq.shape[0])
    dst = np.linspace(0.0, 1.0, length)
    out = np.empty((length, seq.shape[1]), dtype=np.float32)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(dst, src, seq[:, d])
    return out


REFERENCE_FPS: float = 25.0  # frame rate of the INCLUDE videos


def add_motion_features(
    frames: NDArray[np.floating], fps: float = REFERENCE_FPS
) -> NDArray[np.float32]:
    """Append movement channels to ``(T, 134)`` frame features -> ``(T, 140)``.

    * wrist velocity of each slot (frame-to-frame difference of the wrist
      image position; zero while that hand is absent), and
    * the vector from the left wrist to the right wrist (zero unless both are
      visible) - a cue for two-hand coordination.

    Velocities are scaled by ``fps / REFERENCE_FPS`` so they mean "movement per
    1/25 s" whatever the capture rate - a webcam running at 15 fps and a 25 fps
    dataset video then give comparable features.
    """
    frames = np.asarray(frames, dtype=np.float32)
    T = frames.shape[0]
    wrist = np.stack(
        [frames[:, 63:65], frames[:, SEQ_HAND_DIM + 63:SEQ_HAND_DIM + 65]], axis=1
    )  # (T, 2, 2)
    pres = np.stack([frames[:, 66], frames[:, SEQ_HAND_DIM + 66]], axis=1)  # (T, 2)
    vel = np.zeros_like(wrist)
    if T > 1:
        vel[1:] = wrist[1:] - wrist[:-1]
        valid = (pres[1:] > 0) & (pres[:-1] > 0)
        vel[1:] *= valid[:, :, None]
        vel *= float(fps) / REFERENCE_FPS
    rel = (wrist[:, 1] - wrist[:, 0]) * ((pres[:, 0] > 0) & (pres[:, 1] > 0))[:, None]
    return np.concatenate([frames, vel.reshape(T, 4), rel], axis=1).astype(np.float32)


#: Body-relative channels: 13 pose points (26) + wrist / thumb-tip / index-tip of both
#: hand slots relative to the torso (12) + pose-found flag (1).
POSE_FEATURE_DIM: int = 39
SEQ_FEATURE_DIM_POSE: int = SEQ_FEATURE_DIM + POSE_FEATURE_DIM

_TIP_IDX = (0, 4, 8)  # wrist, thumb tip, index tip


def pose_frame_features(
    pose: NDArray[np.floating],
    pose_present: NDArray[np.bool_],
    raw: NDArray[np.floating],
    present: NDArray[np.bool_],
) -> NDArray[np.float32]:
    """Body-relative features ``(T, 39)`` for a clip.

    All positions are expressed relative to the mid-shoulder point and divided by
    the shoulder width, so they do not depend on where the signer stands or how far
    they are from the camera.  Frames with no pose reuse the last good pose (the
    torso barely moves during a sign); frames before the first pose are zero with
    the flag off.  Hand points of an absent hand are zero.
    """
    from visionsense.vision.pose_detector import L_SHOULDER, R_SHOULDER

    pose = np.asarray(pose, dtype=np.float32)
    T = pose.shape[0]
    found = np.asarray(pose_present, dtype=bool).copy()
    last = None
    filled = pose.copy()
    for t in range(T):
        if found[t]:
            last = pose[t]
        elif last is not None:
            filled[t] = last
    valid = np.zeros(T, dtype=bool)
    if found.any():
        first = int(np.flatnonzero(found)[0])
        valid[first:] = True
    out = np.zeros((T, POSE_FEATURE_DIM), dtype=np.float32)
    for t in np.flatnonzero(valid):
        ls, rs = filled[t, L_SHOULDER, :2], filled[t, R_SHOULDER, :2]
        centre = (ls + rs) / 2.0
        scale = max(float(np.linalg.norm(ls - rs)), 1e-3)
        out[t, :26] = ((filled[t, :, :2] - centre) / scale).ravel()
        k = 26
        for slot in range(2):
            for j in _TIP_IDX:
                if present[t, slot]:
                    out[t, k:k + 2] = (raw[t, slot, j, :2] - centre) / scale
                k += 2
        out[t, 38] = 1.0
    return np.clip(out, -8.0, 8.0)


def build_sequence(
    raw: NDArray[np.floating],
    present: NDArray[np.bool_],
    length: int = 30,
    max_gap: int = 5,
    fps: float = REFERENCE_FPS,
    pose: Optional[NDArray[np.floating]] = None,
    pose_present: Optional[NDArray[np.bool_]] = None,
) -> NDArray[np.float32]:
    """Full dynamic-sign preprocessing: raw landmarks -> ``(length, D)``.

    Steps: bridge short dropouts, trim to the active segment, build frame
    features, resample to a fixed length, add motion channels.  Used verbatim
    for dataset videos and for live segments.  ``D`` is 140 (hands only) or
    179 when ``pose`` / ``pose_present`` (per-frame, same length as ``raw``) are
    given, which appends the body-relative channels.

    Raises:
        ValueError: if no hand is visible in the clip.
    """
    raw, present = fill_gaps(raw, present, max_gap)
    start, end = active_segment(present, max_gap)
    if end <= start:
        raise ValueError("no hand visible in sequence")
    frames = add_motion_features(sequence_frame_features(raw[start:end], present[start:end]), fps)
    if pose is not None:
        if pose_present is None or len(pose) != len(raw):
            raise ValueError("pose and pose_present must have one entry per frame")
        body = pose_frame_features(pose, pose_present, raw, present)[start:end]
        frames = np.concatenate([frames, body], axis=1)
    # Motion is computed at native frame rate (so speed is meaningful), then
    # all feature groups are resampled together.
    return resample_sequence(frames, length)


def motion_score(raw: NDArray[np.floating], present: NDArray[np.bool_]) -> float:
    """Scale-free amount of movement in a clip (used to flag static signs).

    Mean over frames of (wrist displacement + mean fingertip displacement of the
    wrist-centred hand) divided by the hand scale.  Near 0 for held poses.
    """
    raw, present = fill_gaps(raw, present)
    start, end = active_segment(present)
    if end - start < 3:
        return 0.0
    seg, pr = raw[start:end], present[start:end]
    scores = []
    for h in range(2):
        ok = pr[:, h]
        if ok.sum() < 3:
            continue
        pts = seg[ok, h]                              # (n, 21, 3)
        palm = np.linalg.norm(pts[:, 9] - pts[:, 0], axis=-1).mean() + 1e-6
        wrist_move = np.linalg.norm(np.diff(pts[:, 0, :2], axis=0), axis=-1).sum()
        centred = pts - pts[:, :1]
        tips = centred[:, [4, 8, 12, 16, 20], :2]
        finger_move = np.linalg.norm(np.diff(tips, axis=0), axis=-1).sum(axis=0).mean()
        scores.append((wrist_move + finger_move) / (palm * len(pts)))
    return float(np.mean(scores)) if scores else 0.0
