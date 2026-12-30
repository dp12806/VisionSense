"""Synthetic landmark sequence -> vision/feature pipeline -> recognition engine.

SIMULATED: hands come from ``hand_factory`` (planar model), not from a camera or
MediaPipe, so these tests check that the stages are wired together and
shape/finite/invariance-correct.  They say nothing about real-world accuracy.
The static classifier here is a Random Forest fitted on synthetic features of
three poses purely to exercise the end-to-end path.
"""

import numpy as np
import pytest

from hand_factory import fist, open_palm, point
from visionsense.recognition.sign_engine import SignRecognitionEngine
from visionsense.recognition.static_classifier import StaticGestureClassifier
from visionsense.vision.feature_extractor import (
    SEQ_FEATURE_DIM, TemporalFeatureExtractor, active_segment, build_sequence, fill_gaps,
)
from visionsense.vision.landmark_extractor import (
    LandmarkExtractor, assign_slots, hands_to_raw, static_frame_features,
)


def _stream(n=30, make=point, drop=(), **kw):
    """Frames of a hand drifting right; frames in *drop* have no hand."""
    raws, pres = [], []
    for i in range(n):
        hands = [] if i in drop else [make(offset=(0.004 * i, 0.0), **kw)]
        r, p = hands_to_raw(assign_slots(hands))
        raws.append(r)
        pres.append(p)
    return np.array(raws), np.array(pres)


# ---------------------------------------------------------------- vision/feature stages
def test_hands_to_slots_to_raw_shapes_and_slot_assignment():
    right, left = point(handedness="Right"), open_palm(handedness="Left")
    slots = assign_slots([right, left])
    assert slots[0] is left and slots[1] is right            # slot 0 = left, 1 = right
    raw, present = hands_to_raw(slots)
    assert raw.shape == (2, 21, 3) and present.tolist() == [True, True]
    assert np.allclose(raw[1, 8, :2], [right.landmarks[8].x, right.landmarks[8].y])
    # incomplete hand data is ignored rather than crashing
    bad = point()
    bad.landmarks = bad.landmarks[:10]
    assert hands_to_raw(assign_slots([bad]))[1].tolist() == [False, False]


def test_static_frame_features_fixed_size_finite_and_pose_sensitive():
    f_point = static_frame_features(assign_slots([point()]))
    f_fist = static_frame_features(assign_slots([fist()]))
    f_none = static_frame_features(assign_slots([]))
    assert f_point.shape == f_fist.shape == f_none.shape == (170,)
    assert np.isfinite(f_point).all() and not np.allclose(f_point, f_fist)
    assert not f_none.any()                                  # missing hands -> zeros
    # same pose, different position/size -> (near) same features
    f_moved = static_frame_features(assign_slots([point(offset=(0.2, -0.1), scale=1.4)]))
    assert np.abs(f_point - f_moved).max() < 0.1


def test_build_sequence_output_contract():
    seq = build_sequence(*_stream(30), length=30)
    assert seq.shape == (30, SEQ_FEATURE_DIM) == (30, 140) and seq.dtype == np.float32
    assert np.isfinite(seq).all()
    # different clip lengths resample to the same fixed length
    for n in (12, 45, 90):
        assert build_sequence(*_stream(n), length=30).shape == (30, 140)


def test_build_sequence_is_scale_invariant_and_distinguishes_gestures():
    a = build_sequence(*_stream(30), length=30)
    big = build_sequence(*_stream(30, scale=1.5), length=30)
    other = build_sequence(*_stream(30, make=open_palm), length=30)
    assert np.abs(a - big).max() < 0.15
    assert np.abs(a - other).mean() > np.abs(a - big).mean() * 3


def test_short_dropouts_are_bridged_but_empty_clip_is_rejected():
    raw, present = _stream(30, drop=(10, 11, 12))
    assert not present[10:13].any()
    raw2, present2 = fill_gaps(raw, present)
    assert present2[10:13].any(axis=1).all()                 # interpolated
    assert active_segment(present2) == (0, 30)
    assert build_sequence(raw, present, 30).shape == (30, 140)   # pipeline copes with the gap
    with pytest.raises(ValueError):
        build_sequence(*_stream(30, drop=range(30)), length=30)


def test_long_dropout_keeps_only_longest_run():
    raw, present = _stream(40, drop=range(5, 20))            # 5 frames, 15-gap, 20 frames
    start, end = active_segment(present)
    assert (start, end) == (20, 40)


def test_temporal_feature_extractor_consumes_frame_features():
    ext = TemporalFeatureExtractor()
    for i in range(ext.window_length + 5):
        ext.add_frame(static_frame_features(assign_slots([point(offset=(0.004 * i, 0))])).astype(np.float64))
    assert ext.is_ready and ext.feature_dim == 170
    seq = ext.get_sequence()
    assert seq.shape == (ext.window_length, 170) and np.isfinite(seq).all()
    ext.reset()
    assert len(ext) == 0


def test_landmark_extractor_handles_missing_hand():
    out = LandmarkExtractor().extract(None)
    assert out.shape == (85,) and not out.any()


# ---------------------------------------------------------------- features -> classifier -> engine
@pytest.fixture(scope="module")
def static_clf():
    rng = np.random.default_rng(0)
    X, y = [], []
    for name, make in (("Point", point), ("Palm", open_palm), ("Fist", fist)):
        for _ in range(40):
            h = make(offset=tuple(rng.normal(0, 0.03, 2)), scale=float(rng.uniform(0.8, 1.2)))
            X.append(static_frame_features(assign_slots([h])))
            y.append(name)
    clf = StaticGestureClassifier()
    clf.train(np.array(X), np.array(y), "random_forest")
    return clf


def _hold(engine, make, n=25, t0=0.0, dt=0.04):
    out, t = [], t0
    for _ in range(n):
        t += dt
        out.append(engine.process([make()], t))
    return out, t


def test_synthetic_held_pose_flows_through_to_accepted_static_sign(static_clf):
    eng = SignRecognitionEngine(static_clf, None, {"Point": "static", "Palm": "static", "Fist": "static"},
                                confidence_threshold=0.6, stability_frames=8, suppression_time=0.5)
    res, t = _hold(eng, point)
    acc = [r.accepted for r in res if r.accepted]
    assert len(acc) == 1 and acc[0].word == "Point" and acc[0].source == "static"
    assert acc[0].confidence >= 0.6
    first = next(i for i, r in enumerate(res) if r.accepted)
    assert first >= 7, "needs the configured number of stable frames before accepting"
    assert all(r.live_label == "Point" for r in res[8:])
    # releasing the hand then showing another pose accepts the new sign
    for _ in range(30):
        t += 0.04
        eng.process([], t)
    res2, _ = _hold(eng, open_palm, t0=t)
    assert [r.accepted.word for r in res2 if r.accepted] == ["Palm"]


def test_moving_hand_is_not_accepted_as_static_sign(static_clf):
    eng = SignRecognitionEngine(static_clf, None, {"Point": "static", "Palm": "static", "Fist": "static"},
                                stability_frames=8)
    t, accepted = 0.0, []
    for i in range(40):
        t += 0.04
        r = eng.process([point(offset=(0.03 * (i % 10), 0))], t)    # fast sweep
        accepted.append(r.accepted)
    assert not any(accepted)


def test_dynamic_segment_reaches_model_as_fixed_shape_batch():
    class Spy:
        seq_len = 30
        batches = []

        def get_classes(self):
            return ["A", "B"]

        def predict_proba_batch(self, X):
            Spy.batches.append(np.asarray(X))
            return np.repeat(np.array([[0.9, 0.1]]), len(X), axis=0)

    eng = SignRecognitionEngine(None, Spy(), {"A": "dynamic", "B": "dynamic"},
                                confidence_threshold=0.6, end_gap=0.5, min_segment_frames=6)
    t, accepted = 0.0, []
    for i in range(30):
        t += 0.04
        accepted.append(eng.process([point(offset=(0.005 * i, 0))], t).accepted)
    for _ in range(25):
        t += 0.04
        accepted.append(eng.process([], t).accepted)
    words = [a.word for a in accepted if a]
    assert words == ["A"]
    assert len(Spy.batches) == 1
    b = Spy.batches[0]
    assert b.ndim == 3 and b.shape[1:] == (30, 140) and np.isfinite(b).all()
    assert b.shape[0] == 3                                  # full clip + two trimmed variants
