"""Locating, validating and loading trained models.

A model counts as *trained* only when **all** of these hold:

* the checkpoint file exists and loads,
* its ``summary.json`` evaluation report exists, was produced on held-out test
  data and names this checkpoint, and
* the class list inside the checkpoint matches the report.

A stray ``.joblib`` / ``.pt`` file alone is reported as *unverified*, and the
UI refuses to present predictions from it as evaluated results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from visionsense.recognition.dynamic_classifier import DynamicEnsemble
from visionsense.recognition.static_classifier import StaticGestureClassifier
from visionsense.training.evaluate import load_report
from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

_KINDS = {
    "static": dict(dir="static", file="best_static.joblib", report="static_model"),
    "dynamic": dict(dir="dynamic", file="best_dynamic.pt", report="dynamic_model"),
    # American Sign Language alphabet + digits: a *static* landmark classifier of its own.
    "asl": dict(dir="asl_static", file="best_asl.joblib", report="asl_static", vocab="asl_vocabulary.json"),
}


@dataclass
class ModelStatus:
    """Availability / trust state of one model family."""

    kind: str
    state: str = "missing"          # missing | unverified | trained | broken
    message: str = ""
    model_path: Optional[Path] = None
    model_name: str = ""
    classes: List[str] = field(default_factory=list)
    accuracy: Optional[float] = None
    macro_f1: Optional[float] = None

    @property
    def usable(self) -> bool:
        """Safe to use for live recognition (trained *and* evaluated)."""
        return self.state == "trained"


class ModelManager:
    """Facade over the ``models/`` and ``reports/`` directories."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else PROJECT_ROOT
        self.models_dir = self.root / "models"
        self.reports_dir = self.root / "reports"

    # ------------------------------------------------------------------
    def model_path(self, kind: str) -> Path:
        k = _KINDS[kind]
        return self.models_dir / k["dir"] / k["file"]

    def report_dir(self, kind: str) -> Path:
        return self.reports_dir / _KINDS[kind]["report"]

    def summary(self, kind: str) -> Optional[Dict[str, Any]]:
        """Parsed ``summary.json`` of *kind*, if present."""
        return load_report(self.report_dir(kind) / "summary.json")

    # ------------------------------------------------------------------
    def status(self, kind: str) -> ModelStatus:
        """Inspect *kind* (``"static"`` or ``"dynamic"``) without trusting file existence."""
        st = ModelStatus(kind=kind, model_path=self.model_path(kind))
        summary = self.summary(kind)
        exists = st.model_path.exists()

        if summary is not None and summary.get("status") == "not_trained":
            st.state, st.message = "missing", summary.get("reason", "Training was skipped.")
            return st
        if not exists:
            st.message = f"No trained {kind} model. Run scripts/train_models.py."
            return st
        if summary is None or "selected" not in summary:
            st.state = "unverified"
            st.message = "Model file present but no evaluation report; metrics unavailable."
            return st
        try:
            clf = self._new(kind)
            clf.load_model(st.model_path)
        except Exception as exc:  # noqa: BLE001
            st.state, st.message = "broken", f"Model failed to load: {exc}"
            return st
        sel = summary["selected"]
        rep = None
        if summary.get("final_model"):       # shipped model is the refit (ensemble) - use its own report
            rep = load_report(self.report_dir(kind) / f"{sel['name']}_refit.json")
        if rep is None:
            rep = load_report(self.report_dir(kind) / f"{sel['name']}.json")
        if rep is None or "test" not in rep:
            st.state, st.message = "unverified", "Evaluation report for the selected model is missing."
            return st
        if sorted(clf.get_classes()) != sorted(rep["test"].get("classes", [])):
            st.state, st.message = "unverified", "Model classes do not match the evaluation report."
            return st
        st.state = "trained"
        st.model_name = sel["name"]
        st.classes = clf.get_classes()
        st.accuracy = rep["test"]["accuracy"]
        st.macro_f1 = rep["test"]["macro_f1"]
        st.message = (
            f"{sel['name']}: {len(st.classes)} signs, held-out accuracy {st.accuracy:.1%}"
        )
        return st

    # ------------------------------------------------------------------
    @staticmethod
    def _new(kind: str):
        return DynamicEnsemble() if kind == "dynamic" else StaticGestureClassifier()

    def load(self, kind: str, require_trained: bool = True):
        """Return a loaded classifier or ``None`` (never raises for missing models)."""
        st = self.status(kind)
        if require_trained and not st.usable:
            logger.info("%s model not usable: %s", kind, st.message)
            return None
        if st.state in ("missing", "broken"):
            return None
        clf = self._new(kind)
        try:
            clf.load_model(st.model_path)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not load %s model: %s", kind, exc)
            return None
        return clf

    def vocabulary(self, kind: str = "dynamic") -> List[Dict[str, Any]]:
        """Sign metadata from ``data/annotations/vocabulary.json`` (ISL) or the ASL file (or empty)."""
        p = self.root / "data" / "annotations" / _KINDS.get(kind, {}).get("vocab", "vocabulary.json")
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
