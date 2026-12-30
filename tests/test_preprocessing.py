"""Sequence preprocessing and the dataset split (no train/test leakage)."""

import numpy as np
import pytest

from hand_factory import open_palm, point
from visionsense.training.include_dataset import VideoEntry, assign_groups, split_of
from visionsense.vision.feature_extractor import (
    SEQ_FEATURE_DIM, TemporalFeatureExtractor, active_segment, build_sequence, fill_gaps,
    motion_score, resample_sequence,
)
from visionsense.vision.landmark_extractor import assign_slots, hands_to_raw


def clip(n=40, moving=True, absent=(), both=False):
    raws, pres = [], []
    for t in range(n):
        off = (0.004 * t, 0.0) if moving else (0.0, 0.0)
        hs = [point(handedness="Right", offset=off)]
        if both:
            hs.append(open_palm(handedness="Left", offset=(-0.2, 0)))
        r, p = hands_to_raw(assign_slots([] if t in absent else hs))
        raws.append(r)
        pres.append(p)
    return np.stack(raws), np.stack(pres)


def test_resample_length_and_endpoints():
    seq = np.arange(20, dtype=np.float32).reshape(10, 2)
    out = resample_sequence(seq, 30)
    assert out.shape == (30, 2)
    np.testing.assert_allclose(out[0], seq[0])
    np.testing.assert_allclose(out[-1], seq[-1])
    assert resample_sequence(seq[:1], 5).shape == (5, 2)
    with pytest.raises(ValueError):
        resample_sequence(seq[:0], 5)


@pytest.mark.parametrize("length", [10, 30, 45])
def test_sequence_length_is_configurable(length):
    raw, pres = clip()
    assert build_sequence(raw, pres, length=length).shape == (length, SEQ_FEATURE_DIM)


def test_active_segment_trims_and_bridges_gaps():
    raw, pres = clip(40, absent=set(range(0, 6)) | set(range(30, 40)) | {15, 16})
    assert active_segment(pres) == (6, 30)      # edges trimmed, 2-frame gap bridged


def test_active_segment_empty_and_too_short():
    assert active_segment(np.zeros((10, 2), bool)) == (0, 0)
    p = np.zeros((10, 2), bool)
    p[3, 1] = True
    assert active_segment(p) == (0, 0)


def test_build_sequence_without_hand_raises():
    raw, pres = clip(20, absent=set(range(20)))
    with pytest.raises(ValueError):
        build_sequence(raw, pres)


def test_fill_gaps_interpolates_short_dropouts_only():
    raw, pres = clip(30, absent={10, 11, 20, 21, 22, 23, 24, 25, 26, 27})
    # absent frames carry zero landmarks; interpolation must restore plausible values
    r2, p2 = fill_gaps(raw, pres, max_gap=3)
    assert p2[10:12, 1].all()                    # 2-frame gap filled
    assert not p2[21:27, 1].any()                # long gap left alone
    step = (raw[12, 1, 8, 0] - raw[9, 1, 8, 0]) / 3
    assert r2[10, 1, 8, 0] == pytest.approx(raw[9, 1, 8, 0] + step, abs=1e-6)


def test_motion_features_zero_for_static_hand_nonzero_for_moving():
    raw, pres = clip(30, moving=False)
    assert not np.abs(build_sequence(raw, pres)[:, 134:138]).any()
    raw, pres = clip(30, moving=True)
    assert np.abs(build_sequence(raw, pres)[:, 134:138]).max() > 0


def test_velocity_is_frame_rate_normalised():
    raw, pres = clip(30, moving=True)
    v25 = build_sequence(raw, pres, fps=25.0)[:, 134:138]
    v50 = build_sequence(raw, pres, fps=50.0)[:, 134:138]
    np.testing.assert_allclose(v50, 2 * v25, atol=1e-6)


def test_two_hand_coordination_vector_only_when_both_present():
    raw, pres = clip(20, both=True)
    assert np.abs(build_sequence(raw, pres)[:, 138:140]).max() > 0
    raw, pres = clip(20, both=False)
    assert not np.abs(build_sequence(raw, pres)[:, 138:140]).any()


def test_motion_score_separates_static_from_dynamic():
    assert motion_score(*clip(30, moving=False)) < 0.01 < motion_score(*clip(30, moving=True))


def test_temporal_buffer_window_padding_and_reset():
    t = TemporalFeatureExtractor(window_length=5)
    with pytest.raises(RuntimeError):
        t.get_sequence()
    for i in range(3):
        t.add_frame(np.full(4, float(i)))
    assert not t.is_ready
    assert t.get_sequence().shape == (5, 4)          # padded
    for i in range(10):
        t.add_frame(np.full(4, float(i)))
    assert t.is_ready and len(t) == 5                # sliding window
    t.reset()
    assert len(t) == 0 and t.feature_dim is None
    t.add_frame(np.zeros(3))
    with pytest.raises(ValueError):
        t.add_frame(np.zeros(4))


# ---- split ---------------------------------------------------------------
def _entries():
    return [VideoEntry(f"v{n}", "Greetings", "1", "Hello", f"MVI_{n:04d}.MOV", 1, "z", "m")
            for n in (1, 2, 3, 20, 21, 22, 40, 41, 42, 9990, 9991, 9992)]


def test_assign_groups_bursts_and_counter_wraparound():
    es = _entries()
    assign_groups(es)
    by = {e.filename: e for e in es}
    assert by["MVI_9990.MOV"].burst_rank == 0           # 9990 precedes 0001 (counter wraps)
    assert by["MVI_0001.MOV"].burst_rank == 1
    assert by["MVI_0042.MOV"].burst_rank == 3
    assert {e.burst_total for e in es} == {4}
    assert by["MVI_0001.MOV"].group_id == by["MVI_0003.MOV"].group_id != by["MVI_0020.MOV"].group_id


def test_split_holds_out_latest_bursts_and_has_no_group_leakage():
    es = _entries()
    assign_groups(es)
    splits = {e.video_id: split_of(e) for e in es}
    assert {splits[f"v{n}"] for n in (40, 41, 42)} == {"test"}
    assert {splits[f"v{n}"] for n in (20, 21, 22)} == {"validation"}
    per_group = {}
    for e in es:
        per_group.setdefault(e.group_id, set()).add(split_of(e))
    assert all(len(v) == 1 for v in per_group.values())   # no take-group in two splits


def test_split_small_signs_keep_training_data():
    e = VideoEntry("a", "G", "1", "X", "MVI_0001.MOV", 1, "z", "m")
    assign_groups([e])
    assert split_of(e) == "train"
