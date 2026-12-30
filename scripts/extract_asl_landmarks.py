"""Convert the ASL-HG photos into hand-landmark feature vectors (no images are kept).

ASL-HG (Pranto et al., Mendeley Data, doi 10.17632/j4y5w2c8w9.1, CC BY 4.0): 36,000 photos,
36 classes (A-Z, 0-9), 10 volunteers.  File names are ``asl_dataset/<class>/P<signer>_<class>_<n>.jpg``,
so the signer is known and the train/test split can be **signer-independent**.

Each photo is run through the MediaPipe Hand Landmarker; the 170-value static feature vector
(`static_frame_features`, the same one used live) is stored.  Every photo is processed twice, as
is and mirrored, because photos may be selfie-mirrored and signers may be left- or right-handed.

    python scripts/extract_asl_landmarks.py --workers 4

Input : data/raw/ASL_HG/inner/ASL_Raw_Images.zip  (unpacked from the downloaded dataset zip)
Output: data/processed/asl_features.npz  +  data/annotations/asl_vocabulary.json
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NAME_RE = re.compile(r"asl_dataset/([A-Za-z0-9])/P(\d+)_([A-Za-z0-9])_(\d+)\.jpe?g$", re.I)
DEFAULT_ZIP = ROOT / "data" / "raw" / "ASL_HG" / "inner" / "ASL_Raw_Images.zip"
_STATE: dict = {}


def _init(zip_path: str, max_side: int) -> None:
    from visionsense.vision.hand_detector import HandDetector
    from visionsense.vision.landmark_extractor import LandmarkExtractor

    _STATE["zip"] = zipfile.ZipFile(zip_path)
    _STATE["det"] = HandDetector(max_num_hands=2, min_detection_confidence=0.3,
                                 min_tracking_confidence=0.3, video_mode=False)
    _STATE["ext"] = LandmarkExtractor()
    _STATE["max_side"] = max_side


def _features(rgb: np.ndarray):
    from visionsense.vision.landmark_extractor import assign_slots, static_frame_features

    hands = _STATE["det"].detect(rgb)
    if not hands:
        return None
    return static_frame_features(assign_slots(list(hands)), _STATE["ext"])


def _work(member: str):
    """Return ``[(feature_vector, mirrored_flag), ...]`` for one photo (empty if no hand found)."""
    import cv2

    raw = np.frombuffer(_STATE["zip"].read(member), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        return member, []
    h, w = img.shape[:2]
    s = _STATE["max_side"] / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = []
    for flag, view in ((0, rgb), (1, np.ascontiguousarray(rgb[:, ::-1]))):
        f = _features(view)
        if f is not None:
            out.append((f, flag))
    return member, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (quick test)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "asl_features.npz")
    args = ap.parse_args()

    if not args.zip.exists():
        print(f"{args.zip} not found. Unpack ASL_Raw_Images.zip from the downloaded dataset first (see README).")
        return 1
    members = sorted(m for m in zipfile.ZipFile(args.zip).namelist() if NAME_RE.search(m))
    if args.limit:
        members = members[:: max(len(members) // args.limit, 1)][: args.limit]
    print(f"{len(members)} photos, {args.workers} workers", flush=True)

    X, y, signer, mirrored, ids = [], [], [], [], []
    found, seen = Counter(), Counter()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(str(args.zip), args.max_side)) as pool:
        for n, (member, feats) in enumerate(pool.map(_work, members, chunksize=16), 1):
            m = NAME_RE.search(member)
            label, sg = m.group(3).upper(), int(m.group(2))
            seen[label] += 1
            if feats:
                found[label] += 1
            for f, flag in feats:
                X.append(f); y.append(label); signer.append(sg); mirrored.append(flag); ids.append(Path(member).name)
            if n % 2000 == 0:
                print(f"  {n}/{len(members)}  ({time.time() - t0:.0f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.stack(X).astype(np.float32), y=np.array(y), signer=np.array(signer),
                        mirrored=np.array(mirrored, np.int8), ids=np.array(ids))
    classes = sorted(seen)
    rate = {c: round(found[c] / seen[c], 3) for c in classes}
    vocab = [{"name": c, "type": "static", "category": "digit" if c.isdigit() else "letter",
              "language": "American Sign Language", "dataset": "ASL-HG (CC BY 4.0)",
              "hand_detected_rate": rate[c]} for c in classes]
    (ROOT / "data" / "annotations").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "annotations" / "asl_vocabulary.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    print(f"saved {len(y)} feature vectors to {args.out}  ({time.time() - t0:.0f}s)")
    print("hand detected in photos, per class:", rate)
    print("signers:", sorted(set(signer)), " mirrored share:", round(float(np.mean(mirrored)), 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
