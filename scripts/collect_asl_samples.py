"""Record your own ASL letters / numbers (landmark numbers only) and measure live accuracy.

Why: the ASL model was trained on studio photos of 10 other people.  Your webcam, hand and room
differ, so a few seconds of *your* hand for each sign closes most of that gap - and scoring the current
model on those frames tells us the true live accuracy.

Privacy / consent: nothing is recorded until you consent (typed phrase or --yes-i-consent).  No video or
image is saved - only 21-point hand-landmark features per frame.  Delete ``data/processed/asl_custom/`` to
remove everything.

    python scripts/collect_asl_samples.py --auto            # all 36 signs, 3 s each, hands-free
    python scripts/collect_asl_samples.py --auto --signs A B C 1 2 3 --rounds 2

For every sign: a 3 s countdown (the training photo of the sign is shown for reference), then 3 s of
recording while you HOLD the sign, moving the hand slightly.  Keys: Q / ESC quit, S skip this sign.
The summary printed at the end scores the CURRENT model on what you just recorded (before retraining).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONSENT = "I CONSENT"
ORDER = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
HINTS = ["hand centred", "hand a little closer", "hand a little further", "tilt the hand slightly",
         "hand slightly left", "hand slightly right"]


def _reference_images(sheet_zip: Path) -> dict:
    """One training photo per sign (volunteer P3) for on-screen reference; empty if the zip is absent."""
    out: dict = {}
    if not sheet_zip.exists():
        return out
    import cv2

    pat = re.compile(r"asl_dataset/(\w)/P3_(\w)_\d+\.jpg$")
    z = zipfile.ZipFile(sheet_zip)
    for n in sorted(z.namelist()):
        m = pat.search(n)
        if m and m.group(1) not in out:
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            s = 150 / max(h, w)
            out[m.group(1)] = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signs", nargs="*", default=ORDER)
    ap.add_argument("--seconds", type=float, default=3.0, help="recording time per sign")
    ap.add_argument("--rounds", type=int, default=1, help="repeat the whole list (vary position each time)")
    ap.add_argument("--signer", default="me")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--auto", action="store_true", help="hands-free: countdown, then record automatically")
    ap.add_argument("--yes-i-consent", action="store_true")
    ap.add_argument("--ref-zip", type=Path, default=ROOT / "data" / "raw" / "ASL_HG" / "inner" / "ASL_Raw_Images.zip")
    args = ap.parse_args()

    print(__doc__.split("For every sign")[0])
    if not args.yes_i_consent and input(f"Type '{CONSENT}' to continue: ").strip() != CONSENT:
        print("No consent given - nothing recorded.")
        return 1

    import cv2

    from visionsense.training.model_manager import ModelManager
    from visionsense.vision.hand_detector import HandDetector
    from visionsense.vision.landmark_extractor import LandmarkExtractor, assign_slots, static_frame_features

    refs = _reference_images(args.ref_zip)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    det, ext = HandDetector(2, video_mode=True), LandmarkExtractor()
    X, y, rnd = [], [], []
    t_start, quit_all = time.monotonic(), False
    try:
        for r in range(args.rounds):
            for sign in args.signs:
                if quit_all:
                    break
                t0 = time.monotonic()
                countdown, rec_s = 3.0, args.seconds
                skip, got = False, 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        quit_all = True
                        break
                    now = time.monotonic()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    hands = det.detect(rgb, int((now - t_start) * 1000))
                    el = now - t0
                    recording = el >= countdown
                    if recording and hands:
                        X.append(static_frame_features(assign_slots(list(hands)), ext))
                        y.append(sign); rnd.append(r); got += 1
                    view = cv2.flip(frame, 1)
                    msg = (f"HOLD  {sign}   ({max(countdown + rec_s - el, 0):.0f}s)" if recording
                           else f"GET READY:  {sign}   ({countdown - el:.0f}s)")
                    cv2.putText(view, msg, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                (0, 0, 255) if recording else (0, 160, 0), 3)
                    cv2.putText(view, f"round {r + 1}/{args.rounds}: {HINTS[r % len(HINTS)]}", (10, 66),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    if not hands:
                        cv2.putText(view, "show your hand", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
                    if sign in refs:
                        ref = refs[sign]
                        view[10:10 + ref.shape[0], view.shape[1] - 10 - ref.shape[1]:view.shape[1] - 10] = ref
                    cv2.imshow("VisionSense - record ASL samples", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        quit_all = True
                        break
                    if key == ord("s"):
                        skip = True
                        break
                    if el >= countdown + rec_s:
                        break
                print(f"  round {r + 1} {sign}: {got} frames{' (skipped)' if skip else ''}", flush=True)
            if quit_all:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        det.close()
    if not y:
        print("Nothing recorded.")
        return 1

    out_dir = ROOT / "data" / "processed" / "asl_custom"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.signer}_{datetime.now():%Y%m%d_%H%M%S}.npz"
    np.savez_compressed(path, X=np.stack(X).astype(np.float32), y=np.array(y), round=np.array(rnd),
                        signer=args.signer)
    print(f"\nSaved {len(y)} frames of {len(set(y))} signs to {path}")

    # --- how well does the CURRENT model do on your hand? -------------------------------------
    model = ModelManager(ROOT).load("asl")
    if model is None:
        return 0
    Xa, ya = np.stack(X), np.array(y)
    cls = np.array(model.get_classes())
    P = model.predict_proba_batch(Xa)
    pred = cls[P.argmax(1)]
    isd = np.array([c.isdigit() for c in cls])
    dig = np.array([c.isdigit() for c in ya])
    print(f"CURRENT model on your recordings: all 36 classes {float((pred == ya).mean()):.1%}"
          f" | letters-only {float((cls[(P[~dig] * ~isd).argmax(1)] == ya[~dig]).mean()) if (~dig).any() else float('nan'):.1%}"
          f" | numbers-only {float((cls[(P[dig] * isd).argmax(1)] == ya[dig]).mean()) if dig.any() else float('nan'):.1%}")
    worst = sorted(((float((pred[ya == s] == s).mean()), s) for s in set(ya)))[:10]
    print("hardest signs for the current model (accuracy, sign):", [(round(a, 2), s) for a, s in worst])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
