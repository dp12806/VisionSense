"""Body-pose feature tests (SIMULATED: synthetic landmark arrays, no camera / no MediaPipe)."""

from __future__ import annotations

import numpy as np
import pytest

from visionsense.recognition.sign_engine import NOT_RECOGNISED, SignRecognitionEngine
from visionsense.vision.feature_extractor import (
    POSE_FEATURE_DIM, SEQ_FEATURE_DIM, SEQ_FEATURE_DIM_POSE, build_sequence, pose_frame_features,
)
from visionsense.vision.pose_detector import L_SHOULDER, N_POSE, R_SHOULDER


def _pose(T: int, cx: float = 0.5, cy: float = 0.4, width: float = 0.14) -> np.ndarray:
    p = np.zeros((T, N_POSE, 3), np.float32)
    p[:, :, 0], p[:, :, 1], p[:, :, 2] = cx, cy, 1.0
    p[:, L_SHOULDER, 0], p[:, R_SHOULDER, 0] = cx - width / 2, cx + width / 2
    return p


def _hands(T: int, x: float = 0.5, y: float = 0.5):
    raw = np.zeros((T, 2, 21, 3), np.float32)
    raw[:, 1, :, 0] = x
    raw[:, 1, :, 1] = y + np.linspace(0, 0.05, 21)[None]
    raw[:, 1, 8, 1] += np.linspace(0, 0.1, T)        # some motion
    present = np.zeros((T, 2), bool)
    present[:, 1] = True
    return raw, present


def test_feature_dims_and_flag():
    raw, present = _hands(20)
    f = pose_frame_features(_pose(20), np.ones(20, bool), raw, present)
    assert f.shape == (20, POSE_FEATURE_DIM) and np.all(f[:, 38] == 1.0)
    assert SEQ_FEATURE_DIM_POSE == SEQ_FEATURE_DIM + POSE_FEATURE_DIM


def test_body_relative_features_ignore_position_and_distance():
    """Moving / scaling the whole signer (body + hand) must not change the features."""
    raw, present = _hands(10, x=0.5, y=0.5)
    a = pose_frame_features(_pose(10), np.ones(10, bool), raw, present)
    k, dx, dy = 0.8, 0.07, -0.05
    raw2 = raw.copy()
    raw2[..., 0] = (raw[..., 0] - 0.5) * k + 0.5 + dx
    raw2[..., 1] = (raw[..., 1] - 0.4) * k + 0.4 + dy
    p2 = _pose(10, cx=0.5 + dx, cy=0.4 + dy, width=0.14 * k)
    b = pose_frame_features(p2, np.ones(10, bool), raw2, present)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_missing_pose_frames_hold_last_pose_and_leading_gap_is_zero():
    raw, present = _hands(6)
    found = np.array([False, False, True, False, True, False])
    f = pose_frame_features(_pose(6), found, raw, present)
    assert np.all(f[:2] == 0) and np.all(f[2:, 38] == 1.0)


def test_no_pose_at_all_gives_zero_block():
    raw, present = _hands(5)
    f = pose_frame_features(_pose(5), np.zeros(5, bool), raw, present)
    assert not f.any()


def test_absent_hand_points_are_zero():
    raw, present = _hands(5)
    f = pose_frame_features(_pose(5), np.ones(5, bool), raw, present)
    assert not f[:, 26:32].any() and f[:, 32:38].any()   # slot 0 absent, slot 1 present


def test_build_sequence_with_and_without_pose():
    raw, present = _hands(40)
    assert build_sequence(raw, present, 30).shape == (30, SEQ_FEATURE_DIM)
    s = build_sequence(raw, present, 30, pose=_pose(40), pose_present=np.ones(40, bool))
    assert s.shape == (30, SEQ_FEATURE_DIM_POSE) and np.isfinite(s).all()
    with pytest.raises(ValueError):
        build_sequence(raw, present, 30, pose=_pose(39), pose_present=np.ones(39, bool))


class _FakeDynamic:
    """Stand-in model: 2 classes, records the input shape it was given."""

    def __init__(self, dim: int) -> None:
        self.input_dim, self.seq_len, self.shapes = dim, 30, []

    def get_classes(self):
        return ["Hello", "Thanks"]

    def predict_proba_batch(self, x):
        self.shapes.append(x.shape)
        return np.tile([0.95, 0.05], (len(x), 1))


def _run_segment(engine, with_pose: bool):
    from visionsense.vision.hand_detector import HandData, HandLandmark

    lm = [HandLandmark(0.5, 0.5 + 0.002 * i, 0.0) for i in range(21)]
    hand = HandData(landmarks=lm, handedness="Right", confidence=0.9)
    t, last = 0.0, None
    for i in range(30):
        t = i / 25.0
        pose = _pose(1)[0] if with_pose else None
        engine.process([hand], t, pose, with_pose)
    for j in range(1, 40):
        last = engine.process([], t + j / 25.0)
        if last.accepted or last.message:
            break
    return last


def test_engine_feeds_pose_channels_to_pose_model():
    model = _FakeDynamic(SEQ_FEATURE_DIM_POSE)
    eng = SignRecognitionEngine(None, model, {"Hello": "dynamic"}, min_margin=0.0)
    assert eng.needs_pose
    res = _run_segment(eng, with_pose=True)
    assert res.accepted is not None and res.accepted.word == "Hello"
    assert model.shapes and model.shapes[0][2] == SEQ_FEATURE_DIM_POSE


def test_engine_rejects_pose_model_when_body_not_visible():
    model = _FakeDynamic(SEQ_FEATURE_DIM_POSE)
    eng = SignRecognitionEngine(None, model, {"Hello": "dynamic"}, min_margin=0.0)
    res = _run_segment(eng, with_pose=False)
    assert res.accepted is None and res.message == NOT_RECOGNISED and not model.shapes


def test_hands_only_model_ignores_pose():
    model = _FakeDynamic(SEQ_FEATURE_DIM)
    eng = SignRecognitionEngine(None, model, {"Hello": "dynamic"}, min_margin=0.0)
    assert not eng.needs_pose
    res = _run_segment(eng, with_pose=True)
    assert res.accepted is not None and model.shapes[0][2] == SEQ_FEATURE_DIM


def test_rejection_gives_a_reason_and_marks_segment_done():
    """Low-confidence finished sign -> not accepted, with a human-readable reason."""
    class Unsure(_FakeDynamic):
        def predict_proba_batch(self, x):
            self.shapes.append(x.shape)
            return np.tile([0.40, 0.35], (len(x), 1)) / 0.75

    model = Unsure(SEQ_FEATURE_DIM_POSE)
    eng = SignRecognitionEngine(None, model, {"Hello": "dynamic"}, min_margin=0.10)
    res = _run_segment(eng, with_pose=True)
    assert res.accepted is None and res.segment_done and res.message == NOT_RECOGNISED
    assert "too close to" in res.reason or "sure" in res.reason
    assert [w for w, _ in res.top_candidates] == ["Hello", "Thanks"]


def test_allowed_signs_masks_look_alike_classes_in_the_static_pipeline():
    """6 vs W look identical to the model; restricting the character set must pick the allowed one."""
    class Confused:
        input_dim = 170
        def get_classes(self): return ["6", "W", "A"]
        def predict_proba_batch(self, x): return np.tile([0.45, 0.40, 0.15], (len(x), 1))

    from visionsense.vision.hand_detector import HandData, HandLandmark

    def run(allowed):
        eng = SignRecognitionEngine(Confused(), None, {"6": "static", "W": "static", "A": "static"},
                                    stability_frames=3, confidence_threshold=0.3, suppression_time=0.0)
        eng.allowed_signs = allowed
        lm = [HandLandmark(0.5 + 0.01 * (i % 5), 0.5 + 0.01 * (i // 5), 0.0) for i in range(21)]
        hand = HandData(landmarks=lm, handedness="Right", confidence=0.9)
        res = None
        for i in range(12):
            res = eng.process([hand], i * 0.04)
            if res.accepted:
                return res.accepted.word
        return None

    assert run(None) == "6"                       # highest raw probability
    assert run({"W", "A"}) == "W"                 # letters only: 6 removed
    assert run({"6"}) == "6"                      # numbers only
