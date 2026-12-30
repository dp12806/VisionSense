"""Static (single-frame) gesture classifier: Random Forest, SVM and MLP.

Input is the per-frame hand-pose vector produced by
:func:`visionsense.vision.landmark_extractor.static_frame_features`.  SVM and
MLP are wrapped in a ``StandardScaler`` pipeline - without scaling they are
dominated by whichever feature has the largest range.

This module is independent of the dynamic (video) classifier.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from visionsense.training.evaluate import compute_metrics

logger = logging.getLogger(__name__)

MODEL_TYPES: Tuple[str, ...] = ("random_forest", "svm", "mlp")


def make_estimator(model_type: str, **params: Any) -> Any:
    """Build an untrained estimator of *model_type* with optional overrides."""
    if model_type == "random_forest":
        defaults = dict(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced")
        return RandomForestClassifier(**{**defaults, **params})
    if model_type == "svm":
        defaults = dict(kernel="rbf", C=10.0, gamma="scale", probability=True,
                        class_weight="balanced", random_state=42)
        return Pipeline([("scale", StandardScaler()), ("clf", SVC(**{**defaults, **params}))])
    if model_type == "mlp":
        defaults = dict(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=600,
                        early_stopping=True, n_iter_no_change=20, random_state=42)
        return Pipeline([("scale", StandardScaler()), ("clf", MLPClassifier(**{**defaults, **params}))])
    raise ValueError(f"Unknown model_type '{model_type}'. Choose from {list(MODEL_TYPES)}")


class StaticGestureClassifier:
    """Train / use a scikit-learn model for single-frame hand poses."""

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._classes: List[str] = []
        self._model_type: Optional[str] = None
        self._params: Dict[str, Any] = {}
        self._input_dim: Optional[int] = None

    # ------------------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        """``True`` once a model has been trained or loaded."""
        return self._model is not None

    @property
    def model_type(self) -> Optional[str]:
        return self._model_type

    @property
    def input_dim(self) -> Optional[int]:
        return self._input_dim

    def get_classes(self) -> List[str]:
        return list(self._classes)

    # ------------------------------------------------------------------
    def train(
        self,
        X: NDArray[np.floating],
        y: Sequence[str],
        model_type: str = "random_forest",
        **params: Any,
    ) -> None:
        """Fit a model.  *params* override the estimator defaults."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be (n_samples, n_features) and match y")
        if len(set(y)) < 2:
            raise ValueError("Need at least two classes to train a classifier")
        est = make_estimator(model_type, **params)
        logger.info("Training %s on %d samples x %d features", model_type, *X.shape)
        # Fit on integer codes: scikit-learn's class_weight handling breaks on string labels that
        # mix digit-like and letter names ("0", "1", "A", ...), e.g. the ASL alphabet + numbers.
        names = sorted({str(v) for v in y})
        code = {n: i for i, n in enumerate(names)}
        est.fit(X, np.array([code[str(v)] for v in y]))
        self._model, self._model_type, self._params = est, model_type, dict(params)
        self._classes = names               # predict_proba columns follow the sorted codes
        self._input_dim = X.shape[1]

    # ------------------------------------------------------------------
    def predict_proba_batch(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        """Class probabilities, shape ``(n, n_classes)`` in ``get_classes()`` order."""
        if not self.is_loaded:
            raise RuntimeError("No static model is loaded.")
        X = np.asarray(X, dtype=np.float32)
        if X.shape[1] != self._input_dim:
            raise ValueError(f"Expected {self._input_dim} features, got {X.shape[1]}")
        return self._model.predict_proba(X)

    def predict(self, features: NDArray[np.floating]) -> Tuple[str, float]:
        """Return ``(label, probability)`` for one feature vector.

        Returns ``("Unknown", 0.0)`` if no model is loaded or the vector has
        the wrong size, so callers can treat a missing model as "no result".
        """
        if not self.is_loaded:
            return ("Unknown", 0.0)
        try:
            probs = self.predict_proba_batch(np.asarray(features).reshape(1, -1))[0]
        except (ValueError, RuntimeError) as exc:
            logger.error("Static prediction failed: %s", exc)
            return ("Unknown", 0.0)
        i = int(np.argmax(probs))
        return self._classes[i], float(probs[i])

    def predict_proba(self, features: NDArray[np.floating]) -> Dict[str, float]:
        """Class -> probability for one feature vector (empty if no model)."""
        if not self.is_loaded:
            return {}
        probs = self.predict_proba_batch(np.asarray(features).reshape(1, -1))[0]
        return {c: float(p) for c, p in zip(self._classes, probs)}

    # ------------------------------------------------------------------
    def evaluate(self, X: NDArray[np.floating], y: Sequence[str]) -> Dict[str, Any]:
        """Evaluate on held-out data using macro-averaged metrics."""
        if not self.is_loaded:
            raise RuntimeError("Cannot evaluate: no model is loaded.")
        probs = self.predict_proba_batch(X)
        y_pred = [self._classes[i] for i in probs.argmax(axis=1)]
        return compute_metrics(list(y), y_pred, self._classes)

    # ------------------------------------------------------------------
    def save_model(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        """Serialise the model with joblib (plus any *extra* metadata)."""
        if not self.is_loaded:
            raise RuntimeError("Cannot save: no model is loaded.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self._model,
                "classes": self._classes,
                "model_type": self._model_type,
                "params": self._params,
                "input_dim": self._input_dim,
                "extra": extra or {},
            },
            path,
        )
        logger.info("Static model saved to %s", path)

    def load_model(self, path: str | Path) -> None:
        """Load a model saved by :meth:`save_model`.

        Only load files produced by this application: joblib uses pickle.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        data = joblib.load(path)
        self._model = data["model"]
        self._classes = list(data["classes"])
        self._model_type = data.get("model_type")
        self._params = data.get("params", {})
        self._input_dim = data.get("input_dim")
        logger.info("Static model loaded from %s (%d classes)", path, len(self._classes))
