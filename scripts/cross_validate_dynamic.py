"""Leave-one-recording-session-out cross-validation of the dynamic sign models.

The INCLUDE file names are one camera counter shared by all signs, so clips are
bucketed by counter into 5 recording sessions; each session is held out in turn
(train on the other four).  Every clip is predicted exactly once, so the overall
accuracy rests on all clips instead of the small fixed test split.  Signer ids are
not published: this is a *new recording session* estimate, not a guaranteed
new-signer estimate.  Fixed 60 epochs (no early stopping on held-out data).

    python scripts/cross_validate_dynamic.py [--ensemble 3] [--models gru lstm]

Results -> reports/dynamic_model/cross_validation.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EDGES = [-70, -30, 10, 50]       # session boundaries on the unwrapped camera counter


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["gru", "lstm"], choices=["gru", "lstm"])
    ap.add_argument("--ensemble", nargs="+", type=int, default=[1, 3], help="seed-ensemble sizes to try")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    from visionsense.recognition.dynamic_classifier import DynamicGestureClassifier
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
    fold = np.digitize([counter[i] for i in ids], EDGES)

    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "clips": int(len(y)),
           "classes": int(len(set(y))), "feature_dim": int(X.shape[2]), "epochs": args.epochs,
           "folds": int(len(EDGES) + 1), "protocol": __doc__.split("\n\n")[1].replace("\n", " "), "results": {}}
    for mt in args.models:
        for ens in args.ensemble:
            accs, correct = [], 0
            for f in range(len(EDGES) + 1):
                tr, te = fold != f, fold == f
                vi = np.flatnonzero(tr)[::7]          # monitoring only: fixed_epochs ignores it for selection
                probs = []
                for seed in range(ens):
                    c = DynamicGestureClassifier()
                    c.train(X[tr], y[tr], X[vi], y[vi], model_type=mt, hidden_size=64, dropout=0.5,
                            seed=seed, epochs=args.epochs, fixed_epochs=True)
                    probs.append(c.predict_proba_batch(X[te]))
                pred = np.array(c.get_classes())[np.mean(probs, 0).argmax(1)]
                accs.append(float((pred == y[te]).mean()))
                correct += int((pred == y[te]).sum())
            key = f"{mt}_ensemble{ens}"
            out["results"][key] = {"per_session_accuracy": accs, "overall_accuracy": correct / len(y)}
            print(key, np.round(accs, 3), f"overall {correct / len(y):.3f}", flush=True)
    path = ROOT / "reports" / "dynamic_model" / "cross_validation.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
