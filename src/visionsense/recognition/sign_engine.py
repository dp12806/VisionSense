"""Live Sign Language recognition engine (UI independent).

Two **separate** pipelines share the hand-landmark front end but not their
models or decision logic:

*Static pipeline* - per-frame pose features -> static classifier ->
:class:`GestureSmoother` (the same label must win for N consecutive frames
while the hand is nearly still) -> confidence + duplicate filter.

*Dynamic pipeline* - landmark frames are collected into a **segment** that
starts when a hand appears and ends when no hand has been seen for
``end_gap`` seconds (or after ``max_seconds``).  The segment is converted with
the exact preprocessing used for training
(:func:`~visionsense.vision.feature_extractor.build_sequence`) and classified
three times (full clip, clip without its first 10 %, clip without its last
10 %).  A sign is accepted only if the averaged confidence passes the
threshold, the top-2 margin is large enough and at least two of the three
variants agree.  Otherwise the engine reports
``"Gesture not recognized. Please try again."`` - it never prints a word just
because a classifier returned *some* label.

Signs are routed by their measured type (``static`` / ``dynamic``) from the
vocabulary file; a pipeline never accepts the other pipeline's signs.  If a
model is missing the pipeline is simply inactive.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence

import numpy as np

from visionsense.recognition.confidence_filter import ConfidenceFilter
from visionsense.recognition.gesture_smoother import GestureSmoother
from visionsense.vision.feature_extractor import SEQ_FEATURE_DIM_POSE, build_sequence
from visionsense.vision.hand_detector import HandData
from visionsense.vision.landmark_extractor import (
    LandmarkExtractor, assign_slots, hands_to_raw, static_frame_features,
)

NOT_RECOGNISED = "Gesture not recognized. Please try again."


@dataclass
class AcceptedSign:
    """A sign that passed every reliability check."""

    word: str
    confidence: float
    source: str  # "static" | "dynamic"


@dataclass
class SignFrameResult:
    """Per-frame output for the UI."""

    hand_present: bool = False
    status: str = "No hand"
    live_label: str = ""          # current best guess (not yet accepted)
    live_confidence: float = 0.0
    accepted: Optional[AcceptedSign] = None
    message: str = ""             # e.g. NOT_RECOGNISED
    reason: str = ""              # why a finished sign was not accepted (for the user)
    segment_done: bool = False    # a dynamic sign was just evaluated (accepted or not)
    segment_frames: int = 0       # frames collected in the current dynamic segment
    top_candidates: List[tuple] = field(default_factory=list)


class SignRecognitionEngine:
    """Turns a stream of detected hands into accepted sign words."""

    def __init__(
        self,
        static_model=None,
        dynamic_model=None,
        sign_types: Optional[Dict[str, str]] = None,
        *,
        seq_len: Optional[int] = None,
        confidence_threshold: float = 0.60,
        min_margin: float = 0.10,
        stability_frames: int = 8,
        suppression_time: float = 2.0,
        end_gap: float = 0.6,
        max_seconds: float = 5.0,
        min_segment_frames: int = 8,
        static_motion_limit: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        #: Optional subset of signs the static model may output (e.g. letters only): the other
        #: classes are masked and the rest renormalised.  Removes look-alikes such as 6 / W.
        self.allowed_signs: Optional[set] = None
        self.static_model = static_model
        self.dynamic_model = dynamic_model
        self.sign_types = sign_types or {}
        self.seq_len = seq_len or (dynamic_model.seq_len if dynamic_model else 30)
        self.confidence_threshold = confidence_threshold
        self.min_margin = min_margin
        self.end_gap = end_gap
        self.max_seconds = max_seconds
        self.min_segment_frames = min_segment_frames
        self.static_motion_limit = static_motion_limit
        self._clock = clock
        self._filter = ConfidenceFilter(confidence_threshold, suppression_time, unknown_threshold=0.0)
        self._smoother = GestureSmoother(
            window_size=max(stability_frames * 2, stability_frames + 2),
            stability_threshold=stability_frames, method="majority_vote",
        )
        self._extractor = LandmarkExtractor()
        self._stability_frames = stability_frames
        self._static_conf: Deque[float] = deque(maxlen=stability_frames)
        self._prev_wrist: Optional[np.ndarray] = None
        self.reset()

    # ------------------------------------------------------------------
    @property
    def static_active(self) -> bool:
        return self.static_model is not None and any(
            t == "static" for t in self.sign_types.values())

    @property
    def needs_pose(self) -> bool:
        """True when the loaded dynamic model was trained with body-pose channels."""
        return getattr(self.dynamic_model, "input_dim", None) == SEQ_FEATURE_DIM_POSE

    @property
    def dynamic_active(self) -> bool:
        return self.dynamic_model is not None

    def reset(self) -> None:
        """Drop the current segment and smoothing state (e.g. on pause / mode switch)."""
        self._raw: List[np.ndarray] = []
        self._present: List[np.ndarray] = []
        self._pose: List[np.ndarray] = []
        self._pose_found: List[bool] = []
        self._times: List[float] = []
        self._seg_start: Optional[float] = None
        self._last_hand: Optional[float] = None
        self._consumed = False
        self._last_static: Optional[str] = None
        self._smoother.reset()
        self._static_conf.clear()
        self._prev_wrist = None

    def set_threshold(self, value: float) -> None:
        self.confidence_threshold = value
        self._filter.confidence_threshold = value

    # ------------------------------------------------------------------
    def process(
        self,
        hands: Sequence[HandData],
        now: Optional[float] = None,
        pose: Optional[np.ndarray] = None,
        pose_found: bool = False,
    ) -> SignFrameResult:
        """Consume one frame of detections (``pose`` is the 13x3 upper-body pose, if tracked)."""
        now = self._clock() if now is None else now
        slots = assign_slots(list(hands))
        raw, present = hands_to_raw(slots)
        has_hand = bool(present.any())
        res = SignFrameResult(hand_present=has_hand)

        if has_hand:
            self._last_hand = now
            if self._seg_start is None:
                self._seg_start, self._consumed = now, False
                self._smoother.reset()
        if self._seg_start is not None:
            self._raw.append(raw)
            self._present.append(present)
            self._pose.append(np.zeros((13, 3), np.float32) if pose is None else np.asarray(pose, np.float32))
            self._pose_found.append(bool(pose_found and pose is not None))
            self._times.append(now)
            res.segment_frames = int(np.sum([p.any() for p in self._present]))

        if has_hand and self.static_active:
            self._static_step(slots, raw, present, now, res)

        if self._seg_start is not None and self.dynamic_active:
            ended = (not has_hand and self._last_hand is not None
                     and now - self._last_hand >= self.end_gap)
            too_long = now - self._seg_start >= self.max_seconds
            if ended or too_long:
                self._finish_segment(res)
                if too_long and has_hand:
                    self.reset()
        elif self._seg_start is not None and not self.dynamic_active and not has_hand:
            if self._last_hand is not None and now - self._last_hand >= self.end_gap:
                self.reset()

        if not has_hand and not res.status.startswith(("Accepted", "Not", "Duplicate")):
            res.status = "No hand" if self._seg_start is None else "Hand lost - finishing sign"
        if not (self.static_active or self.dynamic_active):
            res.status = "No trained model loaded"
        return res

    # ------------------------------------------------------------------
    def _static_step(self, slots, raw, present, now, res: SignFrameResult) -> None:
        wrist = raw[present, 0, :2].mean(axis=0)
        speed = 0.0 if self._prev_wrist is None else float(np.linalg.norm(wrist - self._prev_wrist))
        self._prev_wrist = wrist
        feats = static_frame_features(slots, self._extractor)
        probs = self.static_model.predict_proba_batch(feats[None])[0]
        classes = self.static_model.get_classes()
        if self.allowed_signs:
            mask = np.array([c in self.allowed_signs for c in classes], dtype=float)
            if mask.sum() > 0:
                probs = probs * mask
                total = probs.sum()
                probs = probs / total if total > 0 else probs
        order = np.argsort(probs)[::-1]
        res.top_candidates = [(classes[i], float(probs[i])) for i in order[:3]]
        label, conf = classes[order[0]], float(probs[order[0]])
        # Restrict to signs the vocabulary marks as static.
        if self.sign_types.get(label) != "static":
            self._smoother.reset(); self._static_conf.clear()
            return
        res.live_label, res.live_confidence = label, conf
        if self._consumed and self._last_static and label != self._last_static and conf >= self.confidence_threshold:
            self._consumed = False             # a different sign: fingerspelling can continue without lowering the hand
        if speed > self.static_motion_limit * 0.1:   # hand still moving: not a held pose
            self._smoother.reset(); self._static_conf.clear()
            res.status = "Hold the pose still"
            return
        self._static_conf.append(conf)
        stable = self._smoother.update(label, conf)
        res.status = "Recognizing (static)"
        if stable is None or self._consumed:
            return
        avg = float(np.mean(self._static_conf))
        word = self._filter.filter(stable, avg)
        if word is not None:
            res.accepted = AcceptedSign(word, avg, "static")
            res.status = f"Accepted: {word}"
            self._consumed, self._last_static = True, word
            self._smoother.reset(); self._static_conf.clear()
        elif avg < self.confidence_threshold:
            res.message = NOT_RECOGNISED
            res.status = "Not recognized"

    # ------------------------------------------------------------------
    def _variants(self, raw: np.ndarray, present: np.ndarray, fps: float,
                  pose: Optional[np.ndarray] = None,
                  pose_found: Optional[np.ndarray] = None) -> List[np.ndarray]:
        n = len(raw)
        cuts = [(0, n)]
        k = max(int(0.1 * n), 1)
        if n - 2 * k >= self.min_segment_frames:
            cuts += [(k, n), (0, n - k)]
        seqs = []
        for a, b in cuts:
            try:
                kw = {} if pose is None else dict(pose=pose[a:b], pose_present=pose_found[a:b])
                seqs.append(build_sequence(raw[a:b], present[a:b], self.seq_len, fps=fps, **kw))
            except ValueError:
                continue
        return seqs

    def _finish_segment(self, res: SignFrameResult) -> None:
        raw, present, times = np.array(self._raw), np.array(self._present), self._times
        pose, pose_found = np.array(self._pose), np.array(self._pose_found, dtype=bool)
        consumed = self._consumed
        active = int(present.any(axis=1).sum())
        duration = max(times[-1] - times[0], 1e-3)
        fps = len(times) / duration
        self.reset()
        if consumed or active < self.min_segment_frames:
            return
        if self.needs_pose and not pose_found.any():
            # The model was trained with body context; without it the prediction would be a guess.
            res.message, res.status = NOT_RECOGNISED, "Body not visible - step back so your shoulders are in view"
            return
        seqs = self._variants(raw, present, fps, pose if self.needs_pose else None,
                              pose_found if self.needs_pose else None)
        if not seqs:
            res.message, res.status = NOT_RECOGNISED, "Not recognized"
            return
        probs = self.dynamic_model.predict_proba_batch(np.stack(seqs))
        mean = probs.mean(axis=0)
        classes = self.dynamic_model.get_classes()
        order = np.argsort(mean)[::-1]
        top, second = float(mean[order[0]]), float(mean[order[1]]) if len(order) > 1 else 0.0
        label = classes[order[0]]
        votes = int(sum(int(np.argmax(p)) == int(order[0]) for p in probs))
        res.top_candidates = [(classes[i], float(mean[i])) for i in order[:3]]
        res.live_label, res.live_confidence = label, top

        required_votes = 2 if len(seqs) >= 3 else 1
        sign_type = self.sign_types.get(label, "dynamic")
        ok = (top >= self.confidence_threshold and (top - second) >= self.min_margin
              and votes >= required_votes and sign_type != "static")
        res.segment_done = True
        if not ok:
            res.message, res.status = NOT_RECOGNISED, "Not recognized"
            if top < self.confidence_threshold:
                res.reason = (f"best guess '{label}' only {top:.0%} sure "
                              f"(needs {self.confidence_threshold:.0%})")
            elif (top - second) < self.min_margin:
                res.reason = f"too close to '{classes[order[1]]}' ({second:.0%} vs {top:.0%})"
            else:
                res.reason = "the sign changed during the take - repeat it more steadily"
            return
        word = self._filter.filter(label, top)
        if word is None:       # duplicate within the suppression window
            res.status = f"Duplicate suppressed: {label}"
            return
        res.accepted = AcceptedSign(word, top, "dynamic")
        res.status = f"Accepted: {word}"
