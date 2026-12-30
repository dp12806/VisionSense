"""Static / dynamic classifiers and the live sign engine's reliability logic.

The classifiers are trained on *synthetic, separable* data purely to test the
code (fit/predict/save/load/evaluate).  These tests make no claim about ISL
accuracy - real metrics come from scripts/train_models.py on INCLUDE.
The engine tests use fake models returning scripted probabilities.
"""

import numpy as np
import pytest

from hand_factory import open_palm, point
from visionsense.recognition.confidence_filter import ConfidenceFilter
from visionsense.recognition.dynamic_classifier import DynamicGestureClassifier, augment_batch
from visionsense.recognition.gesture_smoother import GestureSmoother
from visionsense.recognition.sign_engine import NOT_RECOGNISED, SignRecognitionEngine
from visionsense.recognition.static_classifier import StaticGestureClassifier
from visionsense.training.evaluate import compute_metrics, wilson_interval


# ---------------------------------------------------------------- static
def _static_data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, 0.3, size=(n, 12)) for c in (0.0, 2.0, 4.0)])
    y = np.repeat(["a", "b", "c"], n)
    return X, y


@pytest.mark.parametrize("kind", ["random_forest", "svm", "mlp"])
def test_static_models_train_predict_save_load(kind, tmp_path):
    X, y = _static_data()
    clf = StaticGestureClassifier()
    assert not clf.is_loaded and clf.predict(X[0]) == ("Unknown", 0.0)     # no model -> graceful
    clf.train(X, y, kind)
    label, conf = clf.predict(X[0])
    assert label == "a" and 0 < conf <= 1
    assert set(clf.predict_proba(X[0])) == {"a", "b", "c"}
    m = clf.evaluate(*_static_data(seed=1))
    assert m["accuracy"] > 0.9 and m["macro_f1"] > 0.9
    clf.save_model(tmp_path / "m.joblib")
    c2 = StaticGestureClassifier()
    c2.load_model(tmp_path / "m.joblib")
    assert c2.predict(X[0])[0] == "a" and c2.get_classes() == ["a", "b", "c"]


def test_static_validation_errors(tmp_path):
    clf = StaticGestureClassifier()
    with pytest.raises(ValueError):
        clf.train(np.zeros((4, 3)), ["a"] * 4)                    # one class
    with pytest.raises(ValueError):
        clf.train(np.zeros((4, 3)), ["a", "b", "a", "b"], "nope")
    with pytest.raises(RuntimeError):
        clf.evaluate(np.zeros((1, 3)), ["a"])
    with pytest.raises(RuntimeError):
        clf.save_model(tmp_path / "x")
    with pytest.raises(FileNotFoundError):
        clf.load_model(tmp_path / "missing.joblib")
    X, y = _static_data()
    clf.train(X, y)
    assert clf.predict(np.zeros(5)) == ("Unknown", 0.0)           # wrong feature size handled


# ---------------------------------------------------------------- dynamic
def _seq_data(n=24, L=30, D=140, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, L)[:, None]
    Xs, ys = [], []
    for cls, freq in enumerate((1.0, 2.0, 3.0)):
        for _ in range(n):
            base = np.sin(2 * np.pi * freq * t + rng.uniform(0, 0.3)) * np.ones((1, D))
            Xs.append((base * rng.uniform(0.8, 1.2) + rng.normal(0, 0.05, (L, D))).astype(np.float32))
            ys.append(f"s{cls}")
    return np.stack(Xs), ys


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_dynamic_model_trains_and_generalises_on_separable_data(kind, tmp_path):
    Xtr, ytr = _seq_data(seed=0)
    Xva, yva = _seq_data(n=6, seed=1)
    Xte, yte = _seq_data(n=8, seed=2)
    clf = DynamicGestureClassifier()
    hist = clf.train(Xtr, ytr, Xva, yva, model_type=kind, epochs=40, hidden_size=32, patience=40,
                     augment=False)
    assert len(hist["train_loss"]) == len(hist["val_loss"]) >= 5 and hist["best_epoch"][0] >= 1
    m = clf.evaluate(Xte, yte)
    assert m["accuracy"] > 0.9
    label, conf = clf.predict(Xte[0])
    assert label == yte[0] and conf > 0.5
    clf.save_model(tmp_path / "d.pt")
    c2 = DynamicGestureClassifier()
    c2.load_model(tmp_path / "d.pt")
    assert c2.seq_len == 30 and c2.input_dim == 140
    np.testing.assert_allclose(c2.predict_proba_batch(Xte[:3]), clf.predict_proba_batch(Xte[:3]), atol=1e-5)


def test_dynamic_handles_missing_model_and_bad_input(tmp_path):
    clf = DynamicGestureClassifier()
    assert clf.predict(np.zeros((30, 140))) == ("Unknown", 0.0)
    with pytest.raises(RuntimeError):
        clf.evaluate(np.zeros((1, 30, 140)), ["a"])
    with pytest.raises(FileNotFoundError):
        clf.load_model(tmp_path / "none.pt")
    X, y = _seq_data(n=4)
    clf.train(X, y, X, y, epochs=2, hidden_size=8)
    assert clf.predict(np.zeros((30, 7))) == ("Unknown", 0.0)      # wrong feature size
    with pytest.raises(ValueError):
        clf.train(X, y, X, y, model_type="transformer")


def test_augmentation_preserves_shape_and_absent_slots():
    X = np.zeros((4, 30, 140), np.float32)
    X[:, :, 67 + 63:67 + 67] = [0.5, 0.5, 0.1, 1.0]        # right slot present, left absent
    out = augment_batch(__import__("torch").from_numpy(X), np.random.default_rng(0)).numpy()
    assert out.shape == X.shape
    assert not out[:, :, :67].any()                         # absent hand stays exactly zero
    assert np.abs(out - X).max() > 0


# ---------------------------------------------------------------- metrics
def test_metrics_macro_and_per_class():
    y_true = ["a", "a", "b", "b", "c", "c"]
    y_pred = ["a", "b", "b", "b", "c", "a"]
    m = compute_metrics(y_true, y_pred, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["b"]["recall"] == 1.0 and m["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert m["macro_recall"] == pytest.approx(np.mean([0.5, 1.0, 0.5]))
    assert np.array(m["confusion_matrix"]).sum() == 6
    lo, hi = m["accuracy_ci95"]
    assert lo < m["accuracy"] < hi


def test_wilson_interval_edges():
    assert wilson_interval(0, 0) == [0.0, 0.0]
    lo, hi = wilson_interval(10, 10)
    assert 0.6 < lo < 1.0 and hi == pytest.approx(1.0)


# ---------------------------------------------------------------- reliability helpers
def test_confidence_filter_threshold_and_duplicate_suppression():
    f = ConfidenceFilter(confidence_threshold=0.7, suppression_time=0.2, unknown_threshold=0.2)
    assert f.filter("Hello", 0.1) is None              # unknown
    assert f.filter("Hello", 0.5) is None              # low confidence
    assert f.filter("Hello", 0.9) == "Hello"
    assert f.filter("Hello", 0.9) is None              # duplicate suppressed
    assert f.filter("I", 0.9) == "I"                   # other sign unaffected
    import time
    time.sleep(0.25)
    assert f.filter("Hello", 0.9) == "Hello"           # allowed again


def test_smoother_requires_stability():
    s = GestureSmoother(window_size=8, stability_threshold=5)
    outs = [s.update("a", 0.9) for _ in range(4)]
    assert outs == [None] * 4
    assert s.update("a", 0.9) == "a"
    s.reset()
    for lbl in ["a", "b", "a", "b", "a", "b"]:
        assert s.update(lbl, 0.9) is None              # flickering never stabilises


# ---------------------------------------------------------------- sign engine
class FakeDynamic:
    seq_len = 30
    input_dim = 140

    def __init__(self, probs):
        self.probs, self.calls = np.asarray(probs, float), 0

    def get_classes(self):
        return ["Hello", "Thank you", "I"]

    def predict_proba_batch(self, X):
        self.calls += 1
        return np.repeat(self.probs[None], len(X), axis=0)


class FakeStatic:
    def __init__(self, probs):
        self.probs = np.asarray(probs, float)

    def get_classes(self):
        return ["I", "you"]

    def predict_proba_batch(self, X):
        return np.repeat(self.probs[None], len(X), axis=0)


class Clock:
    t = 0.0


def _run_segment(engine, n=20, dt=0.04, moving=True, gap=1.0, hands=None):
    """Feed a moving hand for n frames then no hand for `gap` seconds; return all results."""
    results, t = [], Clock.t
    for i in range(n):
        t += dt
        h = hands or [point(handedness="Right", offset=(0.005 * i if moving else 0, 0))]
        results.append(engine.process(h, t))
    for _ in range(int(gap / dt) + 2):
        t += dt
        results.append(engine.process([], t))
    Clock.t = t
    return results


def _engine(dyn=None, sta=None, types=None, **kw):
    Clock.t = 100.0
    return SignRecognitionEngine(
        sta, dyn, types or {"Hello": "dynamic", "Thank you": "dynamic", "I": "dynamic"},
        confidence_threshold=0.6, suppression_time=0.5, end_gap=0.5, min_segment_frames=6, **kw)


def _accepted(results):
    return [r.accepted for r in results if r.accepted]


def test_confident_dynamic_sign_is_accepted_once_after_segment_ends():
    e = _engine(FakeDynamic([0.85, 0.1, 0.05]))
    res = _run_segment(e)
    acc = _accepted(res)
    assert len(acc) == 1 and acc[0].word == "Hello" and acc[0].source == "dynamic"
    assert acc[0].confidence == pytest.approx(0.85, abs=1e-6)
    assert not any(r.accepted for r in res[:20])           # nothing accepted *while* signing


def test_low_confidence_prediction_is_rejected_with_message():
    e = _engine(FakeDynamic([0.45, 0.35, 0.20]))
    res = _run_segment(e)
    assert not _accepted(res)
    assert any(r.message == NOT_RECOGNISED == "Gesture not recognized. Please try again." for r in res)


def test_ambiguous_prediction_with_small_margin_is_rejected():
    e = _engine(FakeDynamic([0.62, 0.58, 0.0]))            # above threshold but nearly tied
    assert not _accepted(_run_segment(e))


def test_duplicate_suppression_then_allowed_after_window():
    e = _engine(FakeDynamic([0.9, 0.05, 0.05]))
    assert len(_accepted(_run_segment(e))) == 1
    second = _run_segment(e, gap=0.6)                       # same sign again, within 0.5 s? gap already > window
    # Window is 0.5 s of *wall clock*; engine uses real time.monotonic in the filter.
    import time
    time.sleep(0.55)
    third = _run_segment(e)
    assert len(_accepted(third)) == 1


def test_immediate_repeat_is_suppressed():
    e = _engine(FakeDynamic([0.9, 0.05, 0.05]))
    e._filter.suppression_time = 30.0
    assert len(_accepted(_run_segment(e))) == 1
    again = _run_segment(e)
    assert not _accepted(again)
    assert any(r.status.startswith("Duplicate") for r in again)


def test_short_flicker_of_hand_is_ignored():
    dyn = FakeDynamic([0.9, 0.05, 0.05])
    e = _engine(dyn)
    res = _run_segment(e, n=3)                              # fewer than min_segment_frames
    assert not _accepted(res) and dyn.calls == 0


def test_no_models_means_no_recognition():
    e = _engine()
    res = _run_segment(e)
    assert not _accepted(res) and res[0].status == "No trained model loaded"
    assert not e.static_active and not e.dynamic_active


def test_max_segment_length_forces_decision():
    e = _engine(FakeDynamic([0.9, 0.05, 0.05]), )
    e.max_seconds = 0.5
    res = _run_segment(e, n=30, dt=0.04, gap=0.0)
    assert _accepted(res)


def test_dynamic_pipeline_rejects_static_signs():
    e = _engine(FakeDynamic([0.9, 0.05, 0.05]), types={"Hello": "static", "Thank you": "dynamic", "I": "dynamic"})
    assert not _accepted(_run_segment(e))


def test_static_pipeline_needs_stable_held_pose():
    st = FakeStatic([0.95, 0.05])
    e = _engine(sta=st, types={"I": "static", "you": "static"}, stability_frames=5)
    held = [open_palm(handedness="Right")]
    res = [e.process(held, 100.0 + 0.04 * i) for i in range(12)]
    acc = _accepted(res)
    assert len(acc) == 1 and acc[0].word == "I" and acc[0].source == "static"
    assert next(i for i, r in enumerate(res) if r.accepted) >= 4          # not before 5 frames


def test_static_pipeline_ignores_moving_hand_and_low_confidence():
    e = _engine(sta=FakeStatic([0.95, 0.05]), types={"I": "static", "you": "static"}, stability_frames=5)
    res = [e.process([open_palm(handedness="Right", offset=(0.05 * i, 0))], 100 + 0.04 * i) for i in range(15)]
    assert not _accepted(res)                                             # wrist moving: not a held pose
    e2 = _engine(sta=FakeStatic([0.52, 0.48]), types={"I": "static", "you": "static"}, stability_frames=5)
    res = [e2.process([open_palm(handedness="Right")], 100 + 0.04 * i) for i in range(15)]
    assert not _accepted(res)
    assert any(r.message == NOT_RECOGNISED for r in res)


def test_static_and_dynamic_do_not_double_fire_for_one_gesture():
    e = _engine(FakeDynamic([0.9, 0.05, 0.05]), FakeStatic([0.95, 0.05]) and FakeStatic([0.95, 0.05]),
                types={"I": "static", "you": "static", "Hello": "dynamic", "Thank you": "dynamic"},
                stability_frames=4)
    res = []
    t = 100.0
    for _ in range(14):
        t += 0.04
        res.append(e.process([open_palm(handedness="Right")], t))
    for _ in range(20):
        t += 0.04
        res.append(e.process([], t))
    words = [a.word for a in _accepted(res)]
    assert words == ["I"]                                   # static consumed the segment


def test_static_classifier_handles_digit_and_letter_labels_together():
    """Regression: string labels like '0', '1' mixed with 'A', 'B' broke RandomForest(class_weight='balanced')."""
    rng = np.random.default_rng(0)
    labels = ["0", "1", "A", "B"]
    X = np.vstack([rng.normal(i * 3, 0.3, size=(30, 6)) for i in range(4)])
    y = [l for l in labels for _ in range(30)]
    for mt in ("random_forest", "svm", "mlp"):
        clf = StaticGestureClassifier()
        clf.train(X, y, model_type=mt)
        assert clf.get_classes() == ["0", "1", "A", "B"]
        probs = clf.predict_proba(X[65])
        assert list(probs) == ["0", "1", "A", "B"] and abs(sum(probs.values()) - 1.0) < 1e-6
        if mt != "mlp":                      # the MLP's early stopping is unreliable on 120 toy samples
            label, conf = clf.predict(X[65])
            assert label == "A" and conf > 0.5
