"""Model evaluation and report generation.

Every number shown in the Analytics page comes from :func:`compute_metrics`
being run on held-out data and written by :func:`save_report`; nothing is
estimated or hard-coded.  Metrics are computed from predictions only, so they
work for scikit-learn and PyTorch models alike.
"""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def wilson_interval(correct: int, total: int, z: float = 1.96) -> List[float]:
    """95 % Wilson score interval for an accuracy of ``correct / total``."""
    if total == 0:
        return [0.0, 0.0]
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute classification metrics over *class_names*.

    Returns accuracy (+95 % Wilson interval), macro and weighted precision /
    recall / F1, per-class precision / recall / F1 / support and the confusion
    matrix (rows = true class, columns = predicted class, ``class_names``
    order).  Classes absent from the data get zero support and are reported as
    such rather than being dropped.
    """
    labels = list(class_names)
    y_true, y_pred = list(y_true), list(y_pred)
    n = len(y_true)
    correct = int(sum(t == p for t, p in zip(y_true, y_pred)))

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n_samples": n,
        "n_classes": len(labels),
        "accuracy": float(accuracy_score(y_true, y_pred)) if n else 0.0,
        "accuracy_ci95": wilson_interval(correct, n),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, c in enumerate(labels)
        },
        "classes": labels,
        "confusion_matrix": cm.tolist(),
    }


def measure_latency(fn: Callable[[], Any], runs: int = 200, warmup: int = 10) -> Dict[str, float]:
    """Time ``fn()``; returns mean / median / p95 latency in milliseconds."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "runs": runs,
    }


def _plot_confusion(cm: np.ndarray, labels: Sequence[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(labels)
    size = max(5.0, 0.55 * n + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_report(
    report_dir: Path,
    name: str,
    metrics: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist a model report: ``<name>.json``, per-class CSV and confusion PNG.

    Args:
        report_dir: e.g. ``reports/static_model``.
        name: Model identifier, e.g. ``random_forest``.
        metrics: Output of :func:`compute_metrics` (the test-set result).
        extra: Additional JSON-serialisable fields (validation metrics, split
            sizes, training history, latency, hyper-parameters ...).
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "test": metrics,
        **(extra or {}),
    }
    json_path = report_dir / f"{name}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with open(report_dir / f"{name}_per_class.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for c, v in metrics["per_class"].items():
            w.writerow([c, f"{v['precision']:.4f}", f"{v['recall']:.4f}", f"{v['f1']:.4f}", v["support"]])

    cm = np.asarray(metrics["confusion_matrix"])
    if cm.size:
        _plot_confusion(cm, metrics["classes"], report_dir / f"{name}_confusion.png",
                        f"{name} - test confusion matrix")
    return json_path


def load_report(path: Path) -> Optional[Dict[str, Any]]:
    """Load a saved report, returning ``None`` if missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
