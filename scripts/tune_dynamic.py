"""Tune the dynamic sign models with leave-one-recording-session-out CV (parallel).

Same protocol as ``cross_validate_dynamic.py`` (5 recording sessions held out in turn,
every clip predicted once, seed ensemble averaged) but over a grid of model type,
epochs and hidden size.  Settings are chosen by this cross-validated accuracy, **not**
by the fixed 51-clip test split, which stays an untouched final check.

    python scripts/tune_dynamic.py --workers 4

Results -> reports/dynamic_model/tuning.json (best config first).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EDGES = [-70, -30, 10, 50]

_G: dict = {}


def _load():
    from visionsense.training.include_dataset import read_manifest
    from visionsense.training.preprocessing import load_bundles

    b = load_bundles(ROOT / "data")
    X = np.concatenate([b[s].seq_X for s in b])
    y = np.array(sum([list(b[s].seq_y) for s in b], []))
    ids = sum([list(b[s].seq_ids) for s in b], [])
    counter = {}
    for e in read_manifest(ROOT / "data" / "annotations" / "include_manifest.csv"):
        n = int(re.search(r"(\d+)", e.filename).group(1)) % 10000
        counter[e.video_id] = n - 10000 if n >= 5000 else n
    return X, y, np.digitize([counter[i] for i in ids], EDGES)


def _init():
    import torch

    torch.set_num_threads(3)
    _G["X"], _G["y"], _G["fold"] = _load()


def _job(args):
    from visionsense.recognition.dynamic_classifier import DynamicGestureClassifier

    mt, epochs, hidden, drop, fold, seed = args
    X, y, f = _G["X"], _G["y"], _G["fold"]
    tr, te = f != fold, f == fold
    vi = np.flatnonzero(tr)[::7]
    c = DynamicGestureClassifier()
    c.train(X[tr], y[tr], X[vi], y[vi], model_type=mt, hidden_size=hidden, dropout=drop,
            seed=seed, epochs=epochs, fixed_epochs=True)
    return args, c.predict_proba_batch(X[te]), c.get_classes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=["gru", "lstm"])
    ap.add_argument("--epochs", nargs="+", type=int, default=[50, 90])
    ap.add_argument("--hidden", nargs="+", type=int, default=[64, 128])
    args = ap.parse_args()

    X, y, fold = _load()
    configs = list(itertools.product(args.models, args.epochs, args.hidden))
    jobs = [(m, e, h, 0.5, f, s) for (m, e, h) in configs for f in range(len(EDGES) + 1) for s in range(args.seeds)]
    print(f"{len(configs)} configs, {len(jobs)} trainings, {args.workers} workers", flush=True)
    probs: dict = {}
    classes = sorted(set(y))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        for n, (a, p, cls) in enumerate(pool.map(_job, jobs), 1):
            assert list(cls) == classes
            probs.setdefault(a[:3], {}).setdefault(a[4], []).append(p)
            if n % 15 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)

    rows = []
    for cfg, per_fold in probs.items():
        correct, accs = 0, []
        for f, plist in per_fold.items():
            te = fold == f
            pred = np.array(classes)[np.mean(plist, 0).argmax(1)]
            ok = int((pred == y[te]).sum())
            accs.append(ok / te.sum())
            correct += ok
        rows.append({"model": cfg[0], "epochs": cfg[1], "hidden": cfg[2], "seeds": args.seeds,
                     "per_session_accuracy": [round(a, 4) for a in accs],
                     "overall_accuracy": round(correct / len(y), 4), "worst_session": round(min(accs), 4)})
    rows.sort(key=lambda r: -r["overall_accuracy"])
    for r in rows:
        print(r["model"], r["epochs"], r["hidden"], r["per_session_accuracy"], "overall", r["overall_accuracy"])
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "clips": int(len(y)),
           "protocol": "leave-one-recording-session-out, seed ensemble, fixed epochs", "results": rows}
    path = ROOT / "reports" / "dynamic_model" / "tuning.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
