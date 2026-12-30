"""Measured live-pipeline statistics (FPS, latency, recognition counts).

Collected by the studios while they run and persisted to
``reports/runtime_performance.json`` so the Analytics page can show real
numbers.  Nothing here is estimated: with no data the snapshot is empty.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class RuntimeStats:
    """Thread-safe accumulator keyed by pipeline name (e.g. ``"sign"``)."""

    def __init__(self, path: Optional[Path] = None, max_samples: int = 5000) -> None:
        self.path = Path(path) if path else PROJECT_ROOT / "reports" / "runtime_performance.json"
        self._max = max_samples
        self._lock = threading.Lock()
        self._fps: Dict[str, List[float]] = defaultdict(list)
        self._lat: Dict[str, List[float]] = defaultdict(list)
        self._counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._conf: Dict[str, List[float]] = defaultdict(list)

    def frame(self, pipeline: str, fps: float, latency_ms: float) -> None:
        with self._lock:
            if fps > 0:
                self._fps[pipeline].append(float(fps))
            self._lat[pipeline].append(float(latency_ms))
            for d in (self._fps[pipeline], self._lat[pipeline]):
                if len(d) > self._max:
                    del d[: len(d) - self._max]

    def event(self, pipeline: str, kind: str, confidence: Optional[float] = None) -> None:
        """Count an event such as ``accepted`` / ``rejected`` / ``duplicate``."""
        with self._lock:
            self._counts[pipeline][kind] += 1
            if confidence is not None and kind == "accepted":
                self._conf[pipeline].append(float(confidence))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {"updated_at": datetime.now().isoformat(timespec="seconds"), "pipelines": {}}
            for name in set(self._fps) | set(self._lat) | set(self._counts):
                lat, fps = np.asarray(self._lat[name]), np.asarray(self._fps[name])
                out["pipelines"][name] = {
                    "frames": int(len(lat)),
                    "fps_mean": float(fps.mean()) if fps.size else None,
                    "latency_ms_mean": float(lat.mean()) if lat.size else None,
                    "latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else None,
                    "events": dict(self._counts[name]),
                    "mean_accepted_confidence": float(np.mean(self._conf[name])) if self._conf[name] else None,
                }
            return out

    def save(self) -> None:
        snap = self.snapshot()
        if not snap["pipelines"]:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(snap, indent=2), encoding="utf-8")

    def load_saved(self) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
