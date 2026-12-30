"""Model discovery / loading when models are missing, stray, corrupt or trained.

SIMULATED: every "trained" model here is a tiny classifier fitted on synthetic,
separable data inside ``tmp_path``; the real ``models/`` and ``reports/``
directories are never read or written.  Nothing here says anything about real
ISL accuracy.
"""

import json

import numpy as np
import pytest

from hand_factory import point
from visionsense.recognition.dynamic_classifier import DynamicGestureClassifier
from visionsense.recognition.sign_engine import SignRecognitionEngine
from visionsense.recognition.static_classifier import StaticGestureClassifier
from visionsense.training.evaluate import compute_metrics, save_report
from visionsense.training.model_manager import ModelManager


# ---------------------------------------------------------------- helpers
def _static_xy(n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, 0.3, size=(n, 12)) for c in (0.0, 3.0)])
    return X, np.repeat(["a", "b"], n)


_CACHE = {}


def _make_static(root, with_report=True, report_classes=None, selected=True):
    """Build a tiny trained static model + reports under *root*.

    Training/plotting is slow, so each distinct variant is built once and copied.
    """
    import shutil
    key = (with_report, tuple(report_classes or ()), selected)
    if key not in _CACHE:
        import tempfile
        from pathlib import Path
        tpl = Path(tempfile.mkdtemp(prefix="vs_tpl_"))
        X, y = _static_xy()
        clf = StaticGestureClassifier()
        clf.train(X, y, "random_forest")
        clf.save_model(tpl / "models" / "static" / "best_static.joblib")
        if with_report:
            classes = list(report_classes or ["a", "b"])
            m = compute_metrics(list(y), [clf.predict(x)[0] for x in X], classes)
            rdir = tpl / "reports" / "static_model"
            save_report(rdir, "random_forest", m)
            if selected:
                (rdir / "summary.json").write_text(json.dumps({"selected": {"name": "random_forest"}}))
        _CACHE[key] = tpl
    shutil.copytree(_CACHE[key], root, dirs_exist_ok=True)


def _make_dynamic_ckpt(root):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 30, 140)).astype(np.float32)
    X[6:] += 1.5
    y = ["x"] * 6 + ["y"] * 6
    clf = DynamicGestureClassifier()
    clf.train(X, y, X, y, epochs=2, hidden_size=8, num_layers=1, patience=2, augment=False)
    clf.save_model(root / "models" / "dynamic" / "best_dynamic.pt")
    return clf


@pytest.fixture
def mm(tmp_path):
    return ModelManager(tmp_path)


# ---------------------------------------------------------------- missing
def test_everything_missing_is_reported_not_raised(mm):
    for kind in ("static", "dynamic"):
        st = mm.status(kind)
        assert st.state == "missing" and not st.usable
        assert "No trained" in st.message
        assert mm.load(kind) is None
        assert mm.load(kind, require_trained=False) is None
    assert mm.vocabulary() == []          # no vocabulary.json -> empty, not an error


def test_training_skipped_summary_marks_missing_with_reason(mm, tmp_path):
    d = tmp_path / "reports" / "static_model"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"status": "not_trained", "reason": "dataset absent"}))
    st = mm.status("static")
    assert st.state == "missing" and st.message == "dataset absent"
    assert mm.load("static") is None


def test_corrupt_vocabulary_json_is_tolerated(mm, tmp_path):
    p = tmp_path / "data" / "annotations"
    p.mkdir(parents=True)
    (p / "vocabulary.json").write_text("{not json")
    assert mm.vocabulary() == []


# ---------------------------------------------------------------- present but untrained / unverified
def test_model_file_without_report_is_unverified_and_not_loaded_by_default(mm, tmp_path):
    _make_static(tmp_path, with_report=False)
    st = mm.status("static")
    assert st.state == "unverified" and not st.usable and st.accuracy is None
    assert mm.load("static") is None                       # refuses unverified predictions
    clf = mm.load("static", require_trained=False)         # explicit opt-in still works
    assert clf is not None and clf.is_loaded


def test_report_without_selected_entry_is_unverified(mm, tmp_path):
    _make_static(tmp_path, selected=False)
    (tmp_path / "reports" / "static_model" / "summary.json").write_text(json.dumps({"foo": 1}))
    assert mm.status("static").state == "unverified"


def test_missing_per_model_report_is_unverified(mm, tmp_path):
    _make_static(tmp_path)
    (tmp_path / "reports" / "static_model" / "random_forest.json").unlink()
    st = mm.status("static")
    assert st.state == "unverified" and "report" in st.message.lower()
    assert mm.load("static") is None


def test_class_mismatch_between_model_and_report_is_unverified(mm, tmp_path):
    _make_static(tmp_path, report_classes=["a", "b", "zzz"])
    st = mm.status("static")
    assert st.state == "unverified" and "match" in st.message
    assert not st.usable


def test_corrupt_model_file_is_broken_and_load_returns_none(mm, tmp_path):
    _make_static(tmp_path)
    (tmp_path / "models" / "static" / "best_static.joblib").write_bytes(b"garbage, not a pickle")
    st = mm.status("static")
    assert st.state == "broken" and "failed to load" in st.message
    assert mm.load("static") is None
    assert mm.load("static", require_trained=False) is None


def test_corrupt_dynamic_checkpoint_is_broken(mm, tmp_path):
    p = tmp_path / "models" / "dynamic"
    p.mkdir(parents=True)
    (p / "best_dynamic.pt").write_bytes(b"not a torch checkpoint")
    r = tmp_path / "reports" / "dynamic_model"
    r.mkdir(parents=True)
    (r / "summary.json").write_text(json.dumps({"selected": {"name": "lstm"}}))
    st = mm.status("dynamic")
    assert st.state == "broken" and mm.load("dynamic") is None


def test_dynamic_model_file_without_report_is_unverified(mm, tmp_path):
    _make_dynamic_ckpt(tmp_path)
    st = mm.status("dynamic")
    assert st.state == "unverified" and mm.load("dynamic") is None
    clf = mm.load("dynamic", require_trained=False)
    assert clf is not None and clf.is_loaded and clf.get_classes() == ["x", "y"]


# ---------------------------------------------------------------- trained
def test_fully_evaluated_static_model_is_usable(mm, tmp_path):
    _make_static(tmp_path)
    st = mm.status("static")
    assert st.state == "trained" and st.usable
    assert st.classes and sorted(st.classes) == ["a", "b"]
    assert st.accuracy == pytest.approx(1.0) and st.model_name == "random_forest"
    clf = mm.load("static")
    assert clf is not None and clf.predict(_static_xy()[0][0])[0] == "a"


# ---------------------------------------------------------------- classifiers directly
def test_classifiers_reject_missing_files_and_predict_gracefully_unloaded(tmp_path):
    s, d = StaticGestureClassifier(), DynamicGestureClassifier()
    with pytest.raises(FileNotFoundError):
        s.load_model(tmp_path / "nope.joblib")
    with pytest.raises(FileNotFoundError):
        d.load_model(tmp_path / "nope.pt")
    assert not s.is_loaded and not d.is_loaded
    assert s.predict(np.zeros(5)) == ("Unknown", 0.0)
    assert d.predict(np.zeros((30, 140))) == ("Unknown", 0.0)
    assert s.get_classes() == [] and d.get_classes() == []


# ---------------------------------------------------------------- sign engine without models
def test_sign_engine_with_no_models_is_inactive_and_never_accepts():
    e = SignRecognitionEngine(None, None, {})
    assert not e.static_active and not e.dynamic_active
    t, results = 0.0, []
    for i in range(40):
        t += 0.04
        results.append(e.process([point(offset=(0.005 * i, 0))], t))
    for _ in range(40):
        t += 0.04
        results.append(e.process([], t))
    assert not any(r.accepted for r in results)
    assert all(r.status == "No trained model loaded" for r in results)


def test_sign_engine_static_model_without_static_vocabulary_is_inactive():
    class M:
        def get_classes(self):
            return ["a"]

        def predict_proba_batch(self, X):
            raise AssertionError("must not be called")

    e = SignRecognitionEngine(M(), None, {"a": "dynamic"})
    assert not e.static_active
    r = e.process([point()], 1.0)               # must not call the model
    assert r.accepted is None and r.status == "No trained model loaded"


def test_sign_engine_built_from_manager_load_results_when_models_missing(mm):
    """The path the UI takes: manager.load() -> None -> engine still constructs and idles."""
    e = SignRecognitionEngine(mm.load("static"), mm.load("dynamic"), {})
    assert e.process([], 0.0).status == "No trained model loaded"
