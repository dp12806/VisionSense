"""Train and compare the dynamic sequence models (LSTM vs GRU).

Same protocol as the static pipeline: hyper-parameters are chosen on the
validation split, the test split is scored once per family, and the family
with the best validation macro-F1 becomes the live model.  The per-epoch
training history (loss / accuracy on train and validation) is stored in each
report so the Analytics page can plot real training curves.
"""

from __future__ import annotations

import itertools
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from visionsense.recognition.dynamic_classifier import MODEL_TYPES, DynamicEnsemble, DynamicGestureClassifier
from visionsense.training.evaluate import compute_metrics, measure_latency, save_report
from visionsense.training.preprocessing import DatasetBundle
from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

GRID: Dict[str, list] = {"hidden_size": [64, 128], "dropout": [0.3, 0.5], "lr": [2e-3]}


def train_dynamic_models(
    bundles: Dict[str, DatasetBundle],
    report_dir: Path,
    model_path: Path,
    dataset_info: Dict[str, Any],
    epochs: int = 150,
    patience: int = 25,
    seed: int = 42,
    refit: bool = True,
    ensemble_size: int = 5,
    refit_epochs: int | None = None,
    refit_hidden: int | None = None,
    refit_model: str | None = None,
) -> Dict[str, Any]:
    """Train LSTM and GRU, evaluate on the test split, save the best model."""
    report_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = bundles["train"], bundles["validation"], bundles["test"]

    def not_trained(reason: str) -> Dict[str, Any]:
        logger.warning("Dynamic training skipped: %s", reason)
        summary = {"status": "not_trained", "reason": reason,
                   "generated_at": datetime.now().isoformat(timespec="seconds"),
                   "dataset": dataset_info}
        (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    classes = sorted(set(tr.seq_y))
    if len(classes) < 2 or len(va.seq_y) == 0 or len(te.seq_y) == 0:
        return not_trained("Need >= 2 classes and non-empty train / validation / test sequences.")

    keys = list(GRID)
    results: Dict[str, Dict[str, Any]] = {}
    best_models: Dict[str, DynamicGestureClassifier] = {}
    for mtype in MODEL_TYPES:
        t0 = time.time()
        trials = []
        best_val_loss, best = float("inf"), None
        for vals in itertools.product(*GRID.values()):
            params = dict(zip(keys, vals))
            clf = DynamicGestureClassifier()
            hist = clf.train(tr.seq_X, tr.seq_y, va.seq_X, va.seq_y, model_type=mtype,
                             epochs=epochs, patience=patience, seed=seed, **params)
            b = int(hist["best_epoch"][0]) - 1
            val_m = clf.evaluate(va.seq_X, va.seq_y)
            trials.append({"params": params, "best_epoch": b + 1, "val_loss": hist["val_loss"][b],
                           "val_macro_f1": val_m["macro_f1"], "val_accuracy": val_m["accuracy"]})
            # Rank by validation macro-F1, ties broken by validation loss.
            key = (-val_m["macro_f1"], hist["val_loss"][b])
            if best is None or key < best[0]:
                best = (key, clf, params, val_m, hist)
        _, clf, params, val_m, hist = best
        test_m = clf.evaluate(te.seq_X, te.seq_y)
        sample = te.seq_X[:1]
        latency = measure_latency(lambda: clf.predict_proba_batch(sample), runs=100)
        extra = {
            "kind": "dynamic", "best_params": params, "tuning_trials": trials,
            "validation": {k: v for k, v in val_m.items() if k not in ("confusion_matrix", "per_class")},
            "history": {k: v for k, v in hist.items()},
            "latency_single_sequence": latency, "train_seconds": time.time() - t0,
            "seq_len": int(tr.seq_X.shape[1]), "feature_dim": int(tr.seq_X.shape[2]),
            "split_sizes_sequences": {"train": len(tr.seq_y), "validation": len(va.seq_y),
                                      "test": len(te.seq_y)},
            "dataset": dataset_info,
        }
        save_report(report_dir, mtype, test_m, extra)
        b = int(hist["best_epoch"][0]) - 1   # best trial's epoch (``b`` above is the last trial's)
        results[mtype] = {"val_macro_f1": val_m["macro_f1"], "test_accuracy": test_m["accuracy"],
                          "test_macro_f1": test_m["macro_f1"], "latency_ms": latency["mean_ms"],
                          "best_params": params, "best_epoch": b + 1}
        best_models[mtype] = clf
        logger.info("dynamic %s: val F1 %.3f, test acc %.3f", mtype, val_m["macro_f1"], test_m["accuracy"])

    winner = max(results, key=lambda m: results[m]["val_macro_f1"])
    final_model, refit_note = best_models[winner], None
    selected_by_val = winner
    # Final refit: the data is tiny (~13 clips / sign), so the validation clips are folded into
    # training once the architecture, hyper-parameters and epoch count are fixed on validation.
    # The test split stays untouched; the refit model's validation score is no longer
    # independent and is therefore NOT reported - only its test score is.
    if refit:
        # Optional overrides come from ``scripts/tune_dynamic.py`` (cross-validated over sessions),
        # which is a steadier basis than the early-stopped epoch of one small validation split.
        if refit_model:
            winner = refit_model
        w_params = dict(results[winner]["best_params"])
        if refit_hidden:
            w_params["hidden_size"] = refit_hidden
        n_epochs = refit_epochs or max(int(results[winner]["best_epoch"]), 10)
        refit_clf = DynamicEnsemble.fit(
            np.concatenate([tr.seq_X, va.seq_X]), list(tr.seq_y) + list(va.seq_y),
            va.seq_X, va.seq_y, n_members=ensemble_size, seed=seed, model_type=winner,
            epochs=n_epochs, fixed_epochs=True, **w_params)
        refit_m = refit_clf.evaluate(te.seq_X, te.seq_y)
        save_report(report_dir, f"{winner}_refit", refit_m, {
            "kind": "dynamic", "refit_on": "train + validation", "epochs": n_epochs,
            "ensemble_size": ensemble_size,
            "latency_single_sequence": measure_latency(
                lambda: refit_clf.predict_proba_batch(te.seq_X[:1]), runs=50),
            "best_params": w_params, "dataset": dataset_info,
        })
        refit_note = {"model": winner, "epochs": n_epochs, "hidden_size": w_params["hidden_size"],
                      "ensemble_size": ensemble_size, "test_accuracy": refit_m["accuracy"],
                      "test_macro_f1": refit_m["macro_f1"]}
        final_model = refit_clf
        logger.info("dynamic %s refit on train+val: test acc %.3f, macro-F1 %.3f",
                    winner, refit_m["accuracy"], refit_m["macro_f1"])
    final_model.save_model(model_path, extra={
        "selected_by": "validation macro-F1", "refit_on_train_and_validation": bool(refit_note)})
    summary = {
        "status": "trained",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "selected": {"name": winner, "criterion": (
            "highest validation macro-F1" if winner == selected_by_val else
            f"set by cross-validated tuning (reports/dynamic_model/tuning.json); validation picked "
            f"{selected_by_val.upper()}")},
        "comparison": results,
        "classes": classes,
        "dataset": dataset_info,
        "final_model": refit_note,
        "notes": ([
            f"The saved live model is an ensemble of {refit_note['ensemble_size']} {winner.upper()} "
            f"networks (different seeds, probabilities averaged) refit on train + validation "
            f"(fixed {refit_note['epochs']} epochs); its test accuracy is "
            f"{refit_note['test_accuracy']:.3f} (macro-F1 {refit_note['test_macro_f1']:.3f}). "
            "The comparison table above shows the train-only models used for selection."
        ] if refit_note else []) + [
            "Isolated-sign classification on held-out take-groups (latest recording bursts); "
            "signer identity is not published, so this is NOT a signer-independent estimate.",
            "Hand landmarks only: no face, body-pose or facial-expression information is used, so "
            "signs that differ mainly by pointing target or body location can be confused.",
        ],
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
