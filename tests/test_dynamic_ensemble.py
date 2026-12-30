"""DynamicEnsemble tests (real tiny PyTorch models on synthetic sequences; no camera)."""

from __future__ import annotations

import numpy as np
import pytest

from visionsense.recognition.dynamic_classifier import DynamicEnsemble, DynamicGestureClassifier


def _data(n_per=8, L=12, D=10, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c, name in enumerate(["a", "b", "c"]):
        base = np.zeros((L, D), np.float32)
        base[:, c] = 2.0
        for _ in range(n_per):
            X.append(base + 0.1 * rng.standard_normal((L, D)).astype(np.float32))
            y.append(name)
    return np.stack(X), y


@pytest.fixture(scope="module")
def ens():
    X, y = _data()
    return DynamicEnsemble.fit(X, y, X, y, n_members=3, model_type="gru", epochs=15,
                               hidden_size=16, dropout=0.1, fixed_epochs=True), X, y


def test_members_differ_but_average_is_a_distribution(ens):
    e, X, _ = ens
    assert len(e.members) == 3 and e.is_loaded
    p = e.predict_proba_batch(X[:4])
    assert p.shape == (4, 3) and np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    singles = [m.predict_proba_batch(X[:4]) for m in e.members]
    assert not np.allclose(singles[0], singles[1])           # different seeds
    np.testing.assert_allclose(p, np.mean(singles, axis=0), atol=1e-6)


def test_interface_matches_single_classifier(ens):
    e, X, y = ens
    assert e.get_classes() == ["a", "b", "c"] and e.seq_len == 12 and e.input_dim == 10
    label, conf = e.predict(X[0])
    assert label in e.get_classes() and 0.0 <= conf <= 1.0
    assert e.evaluate(X, y)["accuracy"] > 0.9


def test_save_load_roundtrip_and_single_checkpoint_compat(ens, tmp_path):
    e, X, _ = ens
    path = tmp_path / "ens.pt"
    e.save_model(path)
    loaded = DynamicEnsemble()
    loaded.load_model(path)
    assert len(loaded.members) == 3
    np.testing.assert_allclose(loaded.predict_proba_batch(X[:3]), e.predict_proba_batch(X[:3]), atol=1e-5)

    single = tmp_path / "single.pt"
    e.members[0].save_model(single)                           # old single-model checkpoint
    one = DynamicEnsemble()
    one.load_model(single)
    assert len(one.members) == 1
    np.testing.assert_allclose(one.predict_proba_batch(X[:3]), e.members[0].predict_proba_batch(X[:3]), atol=1e-5)


def test_unloaded_ensemble_is_safe(tmp_path):
    e = DynamicEnsemble()
    assert not e.is_loaded and e.predict(np.zeros((12, 10))) == ("Unknown", 0.0)
    with pytest.raises(RuntimeError):
        e.predict_proba_batch(np.zeros((1, 12, 10)))
    with pytest.raises(RuntimeError):
        e.save_model(tmp_path / "x.pt")
    with pytest.raises(FileNotFoundError):
        e.load_model(tmp_path / "missing.pt")
