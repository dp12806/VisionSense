"""Landmark extraction, normalisation, slots, missing / one / two hand handling.
Synthetic hands (see hand_factory.py) - simulated, not camera data."""

import numpy as np
import pytest

from hand_factory import fist, open_palm, point
from visionsense.vision.landmark_extractor import (
    NUM_FEATURES, SEQ_FRAME_DIM, SEQ_HAND_DIM, STATIC_FEATURE_DIM, FrameFeatureBuilder,
    LandmarkExtractor, assign_slots, hands_to_raw, raw_to_hand, sequence_frame_features,
    static_frame_features,
)


def test_feature_vector_size_and_names():
    ex = LandmarkExtractor()
    f = ex.extract(point())
    assert f.shape == (NUM_FEATURES,) == (85,)
    assert len(ex.get_feature_names()) == NUM_FEATURES
    assert np.isfinite(f).all()


def test_missing_hand_gives_zero_vector():
    ex = LandmarkExtractor()
    assert not ex.extract(None).any()
    h = point()
    h.landmarks = h.landmarks[:5]
    assert not ex.extract(h).any()


def test_normalisation_invariant_to_translation_and_scale():
    ex = LandmarkExtractor()
    base = ex.extract(open_palm())
    for scale, off in [(0.6, (0.1, -0.2)), (1.7, (-0.3, 0.1))]:
        np.testing.assert_allclose(ex.extract(open_palm(scale=scale, offset=off)), base, atol=1e-6)


def test_normalised_joints_have_wrist_at_origin_and_unit_extent():
    f = LandmarkExtractor().extract(open_palm(scale=2.0, offset=(0.1, 0.1)))
    joints = f[:63].reshape(21, 3)
    assert np.allclose(joints[0], 0)
    assert pytest.approx(np.linalg.norm(joints, axis=1).max()) == 1.0


def test_different_poses_give_different_features():
    ex = LandmarkExtractor()
    assert np.linalg.norm(ex.extract(fist()) - ex.extract(open_palm())) > 0.5


def test_assign_slots_by_handedness_and_one_hand():
    l, r = point(handedness="Left", offset=(-0.2, 0)), point(handedness="Right", offset=(0.2, 0))
    s = assign_slots([r, l])
    assert s[0] is l and s[1] is r
    s1 = assign_slots([r])
    assert s1[0] is None and s1[1] is r
    assert assign_slots([]) == [None, None]


def test_assign_slots_same_label_falls_back_to_position():
    a, b = point(handedness="Right", offset=(-0.2, 0)), point(handedness="Right", offset=(0.2, 0))
    s = assign_slots([b, a])
    assert s[0] is a and s[1] is b              # nothing dropped; ordered by x


def test_assign_slots_ignores_incomplete_hands_and_limits_to_two():
    bad = point()
    bad.landmarks = bad.landmarks[:3]
    hs = [point(handedness="Left"), point(handedness="Right"), point(handedness="Right")]
    s = assign_slots([bad] + hs)
    assert sum(x is not None for x in s) == 2


def test_sequence_features_shape_and_presence_flags():
    raw, pres = hands_to_raw(assign_slots([point(handedness="Right")]))
    f = sequence_frame_features(raw[None], pres[None])
    assert f.shape == (1, SEQ_FRAME_DIM) == (1, 134)
    assert f[0, 66] == 0 and f[0, SEQ_HAND_DIM + 66] == 1   # left absent, right present
    assert not f[0, :SEQ_HAND_DIM].any()                    # absent slot is all zeros


def test_missing_hand_does_not_corrupt_other_hand_features():
    l, r = point(handedness="Left", offset=(-0.2, 0)), open_palm(handedness="Right", offset=(0.2, 0))
    both = FrameFeatureBuilder()([l, r])
    only_l = FrameFeatureBuilder()([l])
    only_r = FrameFeatureBuilder()([r])
    np.testing.assert_allclose(both[:SEQ_HAND_DIM], only_l[:SEQ_HAND_DIM], atol=1e-6)
    np.testing.assert_allclose(both[SEQ_HAND_DIM:], only_r[SEQ_HAND_DIM:], atol=1e-6)
    assert not FrameFeatureBuilder()([]).any()


def test_sequence_features_vectorised_matches_frame_by_frame():
    raws, pres = [], []
    for off in (0.0, 0.05, 0.1):
        r, p = hands_to_raw(assign_slots([point(offset=(off, 0))]))
        raws.append(r)
        pres.append(p)
    batch = sequence_frame_features(np.stack(raws), np.stack(pres))
    for i in range(3):
        np.testing.assert_allclose(batch[i], sequence_frame_features(raws[i][None], pres[i][None])[0])


def test_sequence_features_bad_shape_raises():
    with pytest.raises(ValueError):
        sequence_frame_features(np.zeros((3, 21, 3)), np.zeros((3, 2), bool))


def test_static_frame_features_two_slots():
    slots = assign_slots([point(handedness="Right")])
    f = static_frame_features(slots)
    assert f.shape == (STATIC_FEATURE_DIM,) == (170,)
    assert not f[:85].any() and f[85:].any()


def test_raw_roundtrip():
    h = open_palm()
    raw, pres = hands_to_raw([None, h])
    back = raw_to_hand(raw[1], 1)
    assert back.handedness == "Right"
    assert back.landmarks[8].y == pytest.approx(h.landmarks[8].y, abs=1e-6)
