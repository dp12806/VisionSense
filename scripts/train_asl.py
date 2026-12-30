"""Train and evaluate the American Sign Language alphabet + digits classifier.

Uses the landmark features from ``scripts/extract_asl_landmarks.py``.  The split is by **signer**
(ASL-HG has 10 volunteers, P1-P10): the model is trained on some people and evaluated on people it
has never seen, which is the honest estimate for a new user.  Random Forest, SVM and MLP are
compared exactly like the other static models (hyper-parameters chosen on validation, test scored once).

    python scripts/train_asl.py
    python scripts/train_asl.py --train-signers 1 2 3 4 5 6 7 --val-signers 8 --test-signers 9 10

Output: models/asl_static/best_asl.joblib, reports/asl_static/*  (real numbers only).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: Lighter than the INCLUDE grids: ~50k training vectors, and a probability SVM is O(n^2).
ASL_GRIDS = {
    "random_forest": {"n_estimators": [200], "max_depth": [None, 24]},
    "svm": {"C": [10.0, 100.0], "gamma": ["scale"]},
    "mlp": {"hidden_layer_sizes": [(256, 128)], "alpha": [1e-3, 1e-2]},
}
SVM_MAX_SAMPLES = 12000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "processed" / "asl_features.npz")
    ap.add_argument("--train-signers", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--val-signers", type=int, nargs="+", default=[8])
    ap.add_argument("--test-signers", type=int, nargs="+", default=[9, 10])
    ap.add_argument("--no-custom", action="store_true",
                    help="ignore your own recordings (data/processed/asl_custom/*.npz)")
    ap.add_argument("--custom-weight", type=int, default=1,
                    help="repeat your recorded frames this many times in the training split")
    args = ap.parse_args()

    from visionsense.training.model_manager import ModelManager
    from visionsense.training.preprocessing import DatasetBundle
    from visionsense.training.train_static import train_static_models

    if not args.features.exists():
        print(f"{args.features} not found. Run scripts/extract_asl_landmarks.py first.")
        return 1
    z = np.load(args.features)
    X, y, signer, ids = z["X"], z["y"].tolist(), z["signer"], z["ids"].tolist()
    groups = {"train": args.train_signers, "validation": args.val_signers, "test": args.test_signers}
    overlap = set(args.train_signers) & set(args.val_signers) | set(args.train_signers) & set(args.test_signers) \
        | set(args.val_signers) & set(args.test_signers)
    if overlap:
        print(f"Signers must not be shared between splits: {sorted(overlap)}")
        return 1

    # Your own consented recordings (scripts/collect_asl_samples.py) join the TRAIN split only, so the
    # validation / test numbers stay those of signers the model has never seen.
    n_custom = 0
    cx, cy, cid = [], [], []
    if not args.no_custom:
        for f in sorted((ROOT / "data" / "processed" / "asl_custom").glob("*.npz")):
            c = np.load(f)
            cx.append(c["X"]); cy += c["y"].tolist(); cid += [f"{f.stem}_{i}" for i in range(len(c["y"]))]
        n_custom = len(cy)
    empty_seq = np.zeros((0, 30, 140), np.float32)
    bundles = {}
    for name, sg in groups.items():
        m = np.isin(signer, sg)
        bx, by, bi = X[m], [y[i] for i in np.flatnonzero(m)], [ids[i] for i in np.flatnonzero(m)]
        if name == "train" and n_custom:
            bx = np.vstack([bx] + [np.concatenate(cx)] * args.custom_weight)
            by += cy * args.custom_weight
            bi += cid * args.custom_weight
        bundles[name] = DatasetBundle(empty_seq, [], [], bx, by, bi)
    info = {
        "dataset": "ASL-HG (Pranto et al., Mendeley Data, doi 10.17632/j4y5w2c8w9.1, CC BY 4.0)",
        "split": "signer-independent", "signers": groups,
        "classes": sorted(set(y)), "feature_dim": int(X.shape[1]),
        "samples": {k: int(len(b.static_y)) for k, b in bundles.items()},
        "mirrored_copies_included": True, "own_recorded_frames_in_train": n_custom * (args.custom_weight if n_custom else 0), "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    print("signer-independent split:", groups)
    print("samples:", info["samples"], flush=True)

    mm = ModelManager(ROOT)
    summary = train_static_models(
        bundles, mm.report_dir("asl"), mm.model_path("asl"), info, grids=ASL_GRIDS,
        max_train_samples={"svm": SVM_MAX_SAMPLES},
        note=("Signer-independent: test photos come from volunteers never seen in training. Studio-style "
              "photos from 10 people in one country - a different webcam, background or lighting will "
              "score lower. MediaPipe detection accuracy is not included. J and Z are motion letters "
              "and are classified from a single frame. The user's own recorded frames are in the training split only."))
    print(json.dumps(summary.get("comparison", summary), indent=2))

    # Per-signer test accuracy of the saved model (how much does the person matter?)
    if summary.get("status") == "trained":
        from visionsense.recognition.static_classifier import StaticGestureClassifier

        clf = StaticGestureClassifier()
        clf.load_model(mm.model_path("asl"))
        te = bundles["test"]
        sg_te = signer[np.isin(signer, args.test_signers)]
        pred = np.array(clf.get_classes())[clf.predict_proba_batch(te.static_X).argmax(1)]
        truth = np.array(te.static_y)
        per = {int(s): round(float((pred[sg_te == s] == truth[sg_te == s]).mean()), 4) for s in sorted(set(sg_te))}
        print("per-signer test accuracy:", per)
        rep = mm.report_dir("asl") / "per_signer_test_accuracy.json"
        rep.write_text(json.dumps(per, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
