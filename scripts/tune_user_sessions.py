"""Leave-one-of-YOUR-sessions-out experiments for the Indian-sign model.

The user's own recordings form separate sessions (``me``, ``me2``, ``me3``).  Each session is held out in
turn (train: INCLUDE clips + the other sessions) and a set of configurations is compared on the pooled
held-out accuracy.  This measures what matters live - signing in a session the model has not seen - far
better than the fixed INCLUDE test split.

    python scripts/tune_user_sessions.py --workers 5

Output: reports/dynamic_model/user_session_cv.json (best first).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SESSIONS = ("me", "me2", "me3")
ABS_WRIST = [63, 64, 130, 131]          # absolute wrist x, y of both hand slots
POSE = list(range(140, 179))            # body-relative channels

CONFIGS = [
    dict(name="baseline lstm64 e90", model="lstm", hidden=64, epochs=90),
    dict(name="gru64 e90", model="gru", hidden=64, epochs=90),
    dict(name="lstm128 e90", model="lstm", hidden=128, epochs=90),
    dict(name="lstm64 e50", model="lstm", hidden=64, epochs=50),
    dict(name="lstm64 e150", model="lstm", hidden=64, epochs=150),
    dict(name="hands only (no pose)", model="lstm", hidden=64, epochs=90, drop=POSE),
    dict(name="no absolute wrist", model="lstm", hidden=64, epochs=90, drop=ABS_WRIST),
    dict(name="strong augmentation x2", model="lstm", hidden=64, epochs=90, aug=2.0),
    dict(name="strong augmentation x3", model="lstm", hidden=64, epochs=90, aug=3.0),
    dict(name="own takes x3", model="lstm", hidden=64, epochs=90, over=3),
]
_G: dict = {}


def _session_of(video_id: str):
    for s in SESSIONS:
        if f"__{s}_" in video_id:
            return s
    return None


def _load():
    from visionsense.training.preprocessing import load_bundles

    b = load_bundles(ROOT / "data")
    tr = b["train"]
    ids = np.array(tr.seq_ids)
    sess = np.array([_session_of(i) or "include" for i in ids])
    return tr.seq_X, np.array(tr.seq_y), sess, b["validation"].seq_X, list(b["validation"].seq_y)


def _init():
    import torch

    torch.set_num_threads(3)
    _G["X"], _G["y"], _G["sess"], _G["Xv"], _G["yv"] = _load()


def _job(args):
    from visionsense.recognition.dynamic_classifier import DynamicGestureClassifier

    ci, cfg, held, seed = args
    X, y, sess = _G["X"], _G["y"], _G["sess"]
    drop = cfg.get("drop", [])
    Xa, Xv = X.copy(), _G["Xv"].copy()
    for d in drop:
        Xa[:, :, d] = 0
        Xv[:, :, d] = 0
    test = sess == held
    train = ~test
    idx = list(np.flatnonzero(train))
    if cfg.get("over", 1) > 1:
        own = np.flatnonzero(train & (sess != "include"))
        idx += list(own) * (cfg["over"] - 1)
    c = DynamicGestureClassifier()
    c.train(Xa[idx], y[idx], Xv, _G["yv"], model_type=cfg["model"], hidden_size=cfg["hidden"], dropout=0.5,
            epochs=cfg["epochs"], fixed_epochs=True, seed=seed, aug_strength=cfg.get("aug", 1.0))
    return ci, held, c.predict_proba_batch(Xa[test]), c.get_classes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    X, y, sess, _, _ = _load()
    held_sessions = [s for s in SESSIONS if (sess == s).any()]
    print("clips per session:", {s: int((sess == s).sum()) for s in held_sessions}, "| INCLUDE:", int((sess == "include").sum()))
    jobs = [(ci, cfg, h, sd) for ci, cfg in enumerate(CONFIGS) for h in held_sessions for sd in range(args.seeds)]
    print(f"{len(CONFIGS)} configs, {len(jobs)} trainings, {args.workers} workers", flush=True)
    acc: dict = {}
    classes = sorted(set(y))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        for n, (ci, held, P, cls) in enumerate(pool.map(_job, jobs), 1):
            acc.setdefault((ci, held), []).append(P)
            if n % 10 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    rows = []
    for ci, cfg in enumerate(CONFIGS):
        correct = total = 0
        per = {}
        for h in held_sessions:
            P = np.mean(acc[(ci, h)], 0)
            test = sess == h
            pred = np.array(classes)[P.argmax(1)]
            ok = int((pred == y[test]).sum())
            per[h] = round(ok / test.sum(), 4)
            correct += ok
            total += int(test.sum())
        rows.append({"config": cfg["name"], "pooled_accuracy": round(correct / total, 4), "per_session": per})
    rows.sort(key=lambda r: -r["pooled_accuracy"])
    for r in rows:
        print(f"{r['pooled_accuracy']:.1%}  {r['config']:28s} {r['per_session']}")
    out = ROOT / "reports" / "dynamic_model" / "user_session_cv.json"
    out.write_text(json.dumps({"generated_at": datetime.now().isoformat(timespec="seconds"),
                               "protocol": "hold out one of the user's recording sessions; train on INCLUDE + the others; "
                                           f"{args.seeds}-seed ensemble, fixed epochs",
                               "results": rows}, indent=2), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
