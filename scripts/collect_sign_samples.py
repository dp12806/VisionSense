"""Record your own sign samples (new-signer data) for training.

Why: the INCLUDE clips are all the data that exist for the vocabulary (~21 per sign,
few signers).  Examples from *you* teach the model your hands, camera and room.

Privacy / consent: nothing is recorded until you type the consent phrase.  **No video
or image is ever saved** - only 21 hand landmarks per hand and a 13-point upper-body
pose per frame (numbers).  Delete ``data/processed/*/custom__*`` and
``data/annotations/custom_manifest.csv`` at any time to remove them.

    python scripts/collect_sign_samples.py --signer me --per-sign 8
    python scripts/collect_sign_samples.py --signs Hello Thank\\ you --per-sign 5

Controls (in the preview window): SPACE = start / stop a take, S = skip sign,
Q or ESC = quit.  A take also ends by itself 1 s after your hands leave the frame.
Stand back so both shoulders and your hands are visible, and sign like you would
in front of a person.  Then retrain:  python scripts/train_models.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONSENT = "I CONSENT"
CUSTOM_FIELDS = ["video_id", "sign_name", "signer", "take", "frames", "created"]
END_GAP_S = 1.0
#: Per-take variation prompts: near-identical takes overfit; real use varies in speed and position.
VARIATIONS = ["normal speed", "a little slower", "a little faster", "sit slightly to the LEFT",
              "sit slightly to the RIGHT", "a bit further back", "a bit closer", "relaxed, natural speed"]


MIN_FPS = 10.0   # slower than this the motion features are unreliable (dim room / busy computer)


def _reference_strip(sign: str, manifest_csv: Path, n: int = 5, height: int = 110):
    """Filmstrip of the real sign (evenly spaced frames of one INCLUDE video), or None."""
    import cv2

    if not manifest_csv.exists():
        return None
    with manifest_csv.open(encoding="utf-8", newline="") as fh:
        paths = [r["local_path"] for r in csv.DictReader(fh)
                 if r.get("sign_name") == sign and r.get("local_path") and Path(r["local_path"]).exists()]
    for path in paths[:3]:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames = []
        for k in range(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (0.1 + 0.8 * k / max(n - 1, 1))))
            ok, f = cap.read()
            if ok:
                sc = height / f.shape[0]
                frames.append(cv2.resize(f, (int(f.shape[1] * sc), height), interpolation=cv2.INTER_AREA))
        cap.release()
        if len(frames) == n:
            strip = cv2.hconcat(frames)
            if strip.shape[1] > 620:                      # fit the 640 px preview
                sc = 620 / strip.shape[1]
                strip = cv2.resize(strip, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            return strip
    return None


def _slug(s: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in s).strip("_")


def _existing_takes(manifest: Path, signer: str) -> dict:
    counts: dict = {}
    if manifest.exists():
        with manifest.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["signer"] == signer:
                    counts[r["sign_name"]] = counts.get(r["sign_name"], 0) + 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signs", nargs="*", default=None, help="signs to record (default: whole vocabulary)")
    ap.add_argument("--per-sign", type=int, default=8)
    ap.add_argument("--signer", default="me", help="label for you (kept local, used only to count takes)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--auto", action="store_true",
                    help="hands-free: 3 s countdown, then each take records by itself")
    ap.add_argument("--yes-i-consent", action="store_true", help="skip the typed consent prompt")
    args = ap.parse_args()

    vocab_path = ROOT / "data" / "annotations" / "vocabulary.json"
    signs = args.signs or [v["name"] for v in json.loads(vocab_path.read_text(encoding="utf-8"))]
    print(__doc__.split("Controls")[0])
    if not args.yes_i_consent and input(f"Type '{CONSENT}' to continue: ").strip() != CONSENT:
        print("No consent given - nothing recorded.")
        return 1

    import cv2

    from visionsense.training.preprocessing import LandmarkClip
    from visionsense.vision.hand_detector import HandDetector
    from visionsense.vision.landmark_extractor import assign_slots, hands_to_raw
    from visionsense.vision.pose_detector import PoseDetector

    lm_dir = ROOT / "data" / "processed" / "landmarks"
    pose_dir = ROOT / "data" / "processed" / "pose"
    manifest = ROOT / "data" / "annotations" / "custom_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    have = _existing_takes(manifest, args.signer)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    hands_det, pose_det = HandDetector(2, video_mode=True), PoseDetector(video_mode=True)
    saved = 0
    try:
        descs = {x["name"]: x.get("description", "") for x in json.loads(
            (ROOT / "data" / "annotations" / "custom_signs.json").read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        descs = {}
    strips: dict = {}
    fps_hist: list = []
    try:
        for sign in signs:
            n_have = have.get(sign, 0)
            take = n_have
            while take < args.per_sign:
                raws, pres, poses, found, times = [], [], [], [], []
                recording, last_hand, quit_all, skip = False, None, False, False
                if sign not in strips:
                    strips[sign] = _reference_strip(sign, ROOT / "data" / "annotations" / "include_manifest.csv")
                t0 = time.monotonic()
                t_ready = t0 + 3.0          # --auto: countdown ends here
                t_stop = t_ready + 10.0     # --auto: give up if no sign is made
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        print("Camera stopped delivering frames.")
                        quit_all = True
                        break
                    now = time.monotonic()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts = int((now - t0) * 1000)
                    hands = hands_det.detect(rgb, ts)
                    pose, pf = pose_det.detect(rgb, ts)
                    raw, present = hands_to_raw(assign_slots(hands))
                    if recording:
                        raws.append(raw); pres.append(present); poses.append(pose); found.append(pf); times.append(now)
                        if present.any():
                            last_hand = now
                        elif last_hand is not None and now - last_hand >= END_GAP_S:
                            break
                    if args.auto:
                        if not recording and now >= t_ready:
                            recording, last_hand = True, None
                        elif recording and now >= t_stop:
                            break
                    view = cv2.flip(frame, 1)
                    msg = (f"RECORDING  {sign}  take {take + 1}/{args.per_sign}" if recording
                           else f"{sign}: take {take + 1}/{args.per_sign}  - SPACE to start")
                    if args.auto and not recording:
                        msg = f"GET READY: {sign}  take {take + 1}/{args.per_sign}  ({t_ready - now:.0f}s)"
                    cv2.putText(view, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 0, 255) if recording else (0, 160, 0), 2)
                    cv2.putText(view, "Vary it: " + VARIATIONS[(take + (hash(sign) % 3)) % len(VARIATIONS)],
                                (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    cv2.putText(view, "shoulders + hands in view | SPACE start/stop | S skip | Q quit",
                                (10, 468), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    if not pf:
                        cv2.putText(view, "step back: shoulders not visible", (10, 56),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
                    fps_hist.append(now)
                    fps_hist[:] = fps_hist[-20:]
                    live_fps = (len(fps_hist) - 1) / max(fps_hist[-1] - fps_hist[0], 1e-3) if len(fps_hist) > 5 else 30.0
                    if live_fps < MIN_FPS:
                        cv2.putText(view, f"TOO SLOW ({live_fps:.0f} fps): turn on more light", (10, 112),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    strip = strips.get(sign)
                    if strip is None and descs.get(sign):
                        desc = descs[sign]
                        for li, chunk in enumerate([desc[i:i + 52] for i in range(0, len(desc), 52)][:3]):
                            cv2.putText(view, chunk, (10, view.shape[0] - 90 + li * 24),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    if strip is not None:
                        sh, sw = strip.shape[:2]
                        sw = min(sw, view.shape[1])
                        view[view.shape[0] - sh - 34:view.shape[0] - 34, :sw] = strip[:, :sw]
                        cv2.putText(view, "how the sign looks (video of the sign):", (10, view.shape[0] - sh - 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.imshow("VisionSense - record signs", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        quit_all = True
                        break
                    if key == ord("s") and not recording:
                        skip = True
                        break
                    if key == 32:
                        if recording:
                            break
                        recording, last_hand = True, None
                if quit_all:
                    break
                if skip:
                    break
                n_hand = int(np.sum([p.any() for p in pres])) if pres else 0
                if n_hand < 8 or not any(found):
                    print(f"  discarded: {n_hand} frames with hands, body found in {sum(found)} frames - try again")
                    continue
                dur = max(times[-1] - times[0], 1e-3)
                fps = len(times) / dur
                if fps < MIN_FPS:
                    print(f"  discarded: camera gave only {fps:.0f} fps (min {MIN_FPS:.0f}) - add light / close other programs")
                    continue
                vid = f"custom__{_slug(sign)}__{_slug(args.signer)}_{take + 1:03d}"
                LandmarkClip(np.stack(raws), np.stack(pres), float(fps), 640, 480).save(lm_dir / f"{vid}.npz")
                pose_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(pose_dir / f"{vid}.npz", pose=np.stack(poses).astype(np.float32),
                                    present=np.array(found, bool))
                new = not manifest.exists()
                with manifest.open("a", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=CUSTOM_FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow({"video_id": vid, "sign_name": sign, "signer": args.signer, "take": take + 1,
                                "frames": len(raws), "created": datetime.now().isoformat(timespec="seconds")})
                print(f"  saved {vid}: {len(raws)} frames @ {fps:.0f} fps")
                take += 1
                saved += 1
            if quit_all:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands_det.close()
        pose_det.close()
    print(f"Done. {saved} new take(s) saved. Retrain with:  python scripts/train_models.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
