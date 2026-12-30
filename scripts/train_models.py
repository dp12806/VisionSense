"""Build datasets from extracted landmarks and train / evaluate all models.

Prerequisites::

    python scripts/prepare_dataset.py           # download videos (resumable)
    python scripts/prepare_dataset.py --manifest-only
    python scripts/extract_landmarks.py         # videos -> landmark clips

Then::

    python scripts/train_models.py              # build + static + dynamic
    python scripts/train_models.py --dynamic    # only LSTM / GRU
    python scripts/train_models.py --motion-threshold 0.35

Signs are classified as *static* or *dynamic* from their **measured** median
motion score (see ``vision.feature_extractor.motion_score``), not by guesswork.
The result is stored in ``data/annotations/vocabulary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionsense.storage.database import DatabaseManager  # noqa: E402
from visionsense.training.include_dataset import CITATION, read_manifest, split_of  # noqa: E402
from visionsense.training.model_manager import ModelManager  # noqa: E402
from visionsense.training.preprocessing import (  # noqa: E402
    LandmarkClip, build_datasets, compute_motion_table, load_bundles, save_bundles,
)
from visionsense.training.train_dynamic import train_dynamic_models  # noqa: E402
from visionsense.training.train_static import train_static_models  # noqa: E402


def build_vocabulary(entries, motion: dict, threshold: float, landmark_dir: Path) -> list:
    """Vocabulary records with data-derived static / dynamic classification."""
    by_sign = defaultdict(list)
    for e in entries:
        by_sign[e.sign_name].append(e)
    vocab = []
    for i, (name, vids) in enumerate(sorted(by_sign.items(), key=lambda kv: (kv[1][0].category, kv[0]))):
        two_hand = []
        for e in vids:
            p = landmark_dir / f"{e.video_id}.npz"
            if p.exists():
                clip = LandmarkClip.load(p)
                active = clip.present.any(axis=1)
                if active.any():
                    two_hand.append(float(clip.present[active].all(axis=1).mean()))
        score = motion.get(name)
        kind = "unknown" if score is None else ("static" if score < threshold else "dynamic")
        vocab.append({
            "id": i,
            "name": name,
            "english_meaning": name,
            "isl_category": vids[0].category.replace("_", " "),
            "type": kind,
            "median_motion_score": None if score is None else round(score, 4),
            "two_hand_fraction": round(float(np.mean(two_hand)), 3) if two_hand else None,
            "dataset_reference": f"INCLUDE (Zenodo 4010759) / {vids[0].category} / sign {vids[0].sign_number}",
            "n_videos": len(vids),
            "description": (
                f"Isolated ISL sign '{name}' from the INCLUDE dataset; "
                f"measured motion {'low (held pose)' if kind == 'static' else 'high (movement)'}; "
                f"both hands visible in {np.mean(two_hand):.0%} of active frames." if two_hand else
                f"Isolated ISL sign '{name}' from the INCLUDE dataset."
            ),
        })
    return vocab


def _custom_signs(data_dir: Path) -> list:
    """Signs registered in ``data/annotations/custom_signs.json`` (user-recorded only, no INCLUDE clips)."""
    try:
        return json.loads((data_dir / "annotations" / "custom_signs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _count_custom_takes(data_dir: Path, name: str) -> int:
    import csv

    p = data_dir / "annotations" / "custom_manifest.csv"
    if not p.exists():
        return 0
    with p.open(encoding="utf-8", newline="") as fh:
        return sum(1 for r in csv.DictReader(fh) if r.get("sign_name") == name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "annotations" / "include_manifest.csv")
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--motion-threshold", type=float, default=0.30,
                    help="median motion score below which a sign is treated as static")
    ap.add_argument("--build", action="store_true", help="only (re)build datasets")
    ap.add_argument("--static", action="store_true", help="only train static models")
    ap.add_argument("--dynamic", action="store_true", help="only train dynamic models")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--refit-epochs", type=int, default=None,
                    help="final-ensemble epochs (e.g. from reports/dynamic_model/tuning.json)")
    ap.add_argument("--refit-hidden", type=int, default=None, help="final-ensemble hidden size")
    ap.add_argument("--refit-model", choices=["lstm", "gru"], default=None, help="final-ensemble type")
    ap.add_argument("--no-custom", action="store_true",
                    help="ignore your own recordings (data/annotations/custom_manifest.csv)")
    ap.add_argument("--no-pose", action="store_true",
                    help="hands-only features even if pose clips exist (data/processed/pose)")
    args = ap.parse_args()
    do_all = not (args.build or args.static or args.dynamic)

    data_dir = ROOT / "data"
    lm_dir = data_dir / "processed" / "landmarks"
    mm = ModelManager(ROOT)

    entries = [e for e in read_manifest(args.manifest) if (lm_dir / f"{e.video_id}.npz").exists()]
    if not entries:
        print("No landmark clips found. Run scripts/extract_landmarks.py first.")
        return 1

    motion = compute_motion_table(entries, lm_dir)
    vocab = build_vocabulary(entries, motion, args.motion_threshold, lm_dir)
    extra = _custom_signs(data_dir)
    for j, x in enumerate(extra):
        vocab.append({
            "id": len(vocab), "name": x["name"], "english_meaning": x.get("meaning", x["name"]),
            "isl_category": "Custom (user-recorded)", "type": "dynamic", "median_motion_score": None,
            "two_hand_fraction": None, "dataset_reference": "User recordings (consent-gated landmark numbers)",
            "n_videos": _count_custom_takes(data_dir, x["name"]), "description": x.get("description", ""),
        })
    (data_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (data_dir / "annotations" / "vocabulary.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    static_signs = [v["name"] for v in vocab if v["type"] == "static"]
    print("Motion scores (median per sign):")
    for v in sorted(vocab, key=lambda v: v["median_motion_score"] or 0):
        print(f"  {v['name']:<16} {v['median_motion_score']}  -> {v['type']}")

    if do_all or args.build:
        pose_dir = data_dir / "processed" / "pose"
        use_pose = pose_dir.is_dir() and not args.no_pose
        bundles, info = build_datasets(args.manifest, lm_dir, args.seq_len, static_signs,
                                       extra_signs=[x["name"] for x in extra],
                                       pose_dir=pose_dir if use_pose else None,
                                       custom_manifest=None if args.no_custom
                                       else data_dir / "annotations" / "custom_manifest.csv")
        info.update({
            "dataset": "INCLUDE (CC-BY-4.0)", "citation": CITATION,
            "split": "take-group, time-held-out (latest burst = test, previous = validation)",
            "signer_independent": False,
            "motion_threshold": args.motion_threshold,
            "built_at": datetime.now().isoformat(timespec="seconds"),
        })
        save_bundles(bundles, info, data_dir)
        if info.get("custom_clips_in_train"):
            print(f"Added {info['custom_clips_in_train']} of your own recorded clips to the train split.")
        print("Sequence counts:", info["sequence_counts"], "| static frames:", info["static_frame_counts"])
        if info["skipped_no_hands"]:
            print(f"Skipped {len(info['skipped_no_hands'])} clips with no usable hand track.")
    else:
        bundles = load_bundles(data_dir)
        info = json.loads((data_dir / "processed" / "dataset_info.json").read_text(encoding="utf-8"))

    db = DatabaseManager()
    if do_all or args.static:
        s = train_static_models(bundles, mm.report_dir("static"), mm.model_path("static"), info)
        print("STATIC:", json.dumps(s.get("comparison", s), indent=2))
        _log_training(db, "static", s, mm)
    if do_all or args.dynamic:
        s = train_dynamic_models(bundles, mm.report_dir("dynamic"), mm.model_path("dynamic"), info,
                                 epochs=args.epochs, refit_epochs=args.refit_epochs,
                                 refit_hidden=args.refit_hidden, refit_model=args.refit_model)
        print("DYNAMIC:", json.dumps(s.get("comparison", s), indent=2))
        _log_training(db, "dynamic", s, mm)
    db.close()
    return 0


def _log_training(db: DatabaseManager, kind: str, summary: dict, mm: ModelManager) -> None:
    """Record the run in SQLite (training history + model metadata)."""
    if summary.get("status") != "trained":
        return
    sel = summary["selected"]["name"]
    comp = summary["comparison"][sel]
    try:
        db.add_training_record(
            model_type=kind, model_name=sel, accuracy=comp["test_accuracy"],
            f1_score=comp["test_macro_f1"],
            config={"val_macro_f1": comp["val_macro_f1"], "classes": summary["classes"]},
        )
        mid = db.add_model_metadata(
            model_type=kind, model_name=sel, file_path=str(mm.model_path(kind)),
            accuracy=comp["test_accuracy"], classes=summary["classes"],
        )
        db.set_active_model(mid, kind)
    except Exception as exc:  # noqa: BLE001 - DB logging must never fail training
        print(f"(could not write training record: {exc})")


if __name__ == "__main__":
    raise SystemExit(main())
