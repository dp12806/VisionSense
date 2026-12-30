"""Train and compare the static classifiers (Random Forest, SVM, MLP).

Protocol (no test-set leakage):

1. For every model family, a small hyper-parameter grid is fitted on the
   **train** split and scored by macro-F1 on the **validation** split.
2. The best configuration per family is evaluated once on the **test** split.
3. The family with the best *validation* macro-F1 is saved as the live model.

Frames of one video always stay in one split (the split is by video / take
group), so adjacent frames never straddle train and test.
"""

from __future__ import annotations

import itertools
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from visionsense.recognition.static_classifier import MODEL_TYPES, StaticGestureClassifier
from visionsense.training.evaluate import compute_metrics, measure_latency, save_report
from visionsense.training.preprocessing import DatasetBundle
from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

GRIDS: Dict[str, Dict[str, list]] = {
    "random_forest": {"n_estimators": [200, 400], "max_depth": [None, 16]},
    "svm": {"C": [1.0, 10.0, 100.0], "gamma": ["scale", 0.01]},
    "mlp": {"hidden_layer_sizes": [(128, 64), (256, 128)], "alpha": [1e-3, 1e-2]},
}


def _grid(space: Dict[str, list]) -> List[Dict[str, Any]]:
    keys = list(space)
    return [dict(zip(keys, vals)) for vals in itertools.product(*space.values())]


def _prefixed(model_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Estimator params -> kwargs for ``make_estimator`` (pipelines use ``clf__``)."""
    if model_type == "random_forest":
        return params
    return params  # make_estimator forwards overrides to the inner estimator


def train_static_models(
    bundles: Dict[str, DatasetBundle],
    report_dir: Path,
    model_path: Path,
    dataset_info: Dict[str, Any],
    min_classes: int = 2,
    grids: Dict[str, Dict[str, list]] | None = None,
    max_train_samples: Dict[str, int] | None = None,
    note: str | None = None,
) -> Dict[str, Any]:
    """Run the full static-model protocol and write reports / the best model.

    Returns the summary dict (also written to ``report_dir/summary.json``).

    ``grids`` overrides :data:`GRIDS`; ``max_train_samples`` caps the training set per model family
    (random, seeded) - needed for the SVM on large datasets.  ``note`` replaces the default
    interpretation note in the summary (e.g. when the split is signer-independent).
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    grids = grids or GRIDS
    max_train_samples = max_train_samples or {}
    tr, va, te = bundles["train"], bundles["validation"], bundles["test"]
    classes = sorted(set(tr.static_y))

    def not_trained(reason: str) -> Dict[str, Any]:
        logger.warning("Static training skipped: %s", reason)
        summary = {"status": "not_trained", "reason": reason,
                   "generated_at": datetime.now().isoformat(timespec="seconds"),
                   "dataset": dataset_info}
        (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if len(classes) < min_classes or len(tr.static_y) == 0:
        return not_trained(
            f"Only {len(classes)} static sign(s) with frames available; need >= {min_classes}."
        )
    if len(va.static_y) == 0 or len(te.static_y) == 0:
        return not_trained("Validation or test split has no static frames.")
    keep = set(classes)
    vmask = [i for i, c in enumerate(va.static_y) if c in keep]
    tmask = [i for i, c in enumerate(te.static_y) if c in keep]
    Xva, yva = va.static_X[vmask], [va.static_y[i] for i in vmask]
    Xte, yte = te.static_X[tmask], [te.static_y[i] for i in tmask]
    if not yva or not yte:
        return not_trained("Validation or test split has no frames for the static classes.")

    results: Dict[str, Dict[str, Any]] = {}
    best_clf: Dict[str, StaticGestureClassifier] = {}
    for mtype in MODEL_TYPES:
        t0 = time.time()
        trials = []
        best_val, best_params, best_model = -1.0, {}, None
        Xtr, ytr = tr.static_X, tr.static_y
        cap = max_train_samples.get(mtype, 0)
        if cap and len(ytr) > cap:
            sel = np.random.default_rng(0).choice(len(ytr), cap, replace=False)
            Xtr, ytr = Xtr[sel], [ytr[i] for i in sel]
        for params in _grid(grids[mtype]):
            clf = StaticGestureClassifier()
            clf.train(Xtr, ytr, model_type=mtype, **_prefixed(mtype, params))
            val_m = clf.evaluate(Xva, yva)
            trials.append({"params": {k: str(v) for k, v in params.items()},
                           "val_macro_f1": val_m["macro_f1"], "val_accuracy": val_m["accuracy"]})
            if val_m["macro_f1"] > best_val:
                best_val, best_params, best_model, best_val_m = val_m["macro_f1"], params, clf, val_m
        test_m = best_model.evaluate(Xte, yte)
        sample = Xte[:1]
        latency = measure_latency(lambda: best_model.predict_proba_batch(sample), runs=100)
        extra = {
            "kind": "static", "best_params": {k: str(v) for k, v in best_params.items()},
            "tuning_trials": trials, "validation": {k: v for k, v in best_val_m.items()
                                                    if k not in ("confusion_matrix", "per_class")},
            "latency_single_frame": latency, "train_seconds": time.time() - t0,
            "split_sizes_frames": {"train": len(tr.static_y), "validation": len(yva), "test": len(yte)},
            "train_samples_used": int(len(ytr)),
            "dataset": dataset_info,
        }
        save_report(report_dir, mtype, test_m, extra)
        results[mtype] = {"val_macro_f1": best_val, "test_accuracy": test_m["accuracy"],
                          "test_macro_f1": test_m["macro_f1"], "latency_ms": latency["mean_ms"]}
        best_clf[mtype] = best_model
        logger.info("static %s: val F1 %.3f, test acc %.3f", mtype, best_val, test_m["accuracy"])

    winner = max(results, key=lambda m: results[m]["val_macro_f1"])
    best_clf[winner].save_model(model_path, extra={"selected_by": "validation macro-F1"})
    summary = {
        "status": "trained",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "selected": {"name": winner, "criterion": "highest validation macro-F1"},
        "comparison": results,
        "classes": classes,
        "dataset": dataset_info,
        "notes": [note] if note else [
            "Metrics are per-frame on held-out take-groups; they are optimistic relative "
            "to unseen signers because signer identity is not available in INCLUDE.",
            "MediaPipe detection accuracy is not part of these numbers.",
        ],
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
