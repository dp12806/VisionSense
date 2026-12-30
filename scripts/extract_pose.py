"""Extract upper-body pose landmarks from the downloaded INCLUDE videos.

Writes ``data/processed/pose/<video_id>.npz`` (``pose (T, 13, 3)``, ``present (T,)``)
alongside the hand landmark clips.  Resumable; only landmarks are stored.

    python scripts/extract_pose.py --workers 4
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _work(args: tuple[str, str, int]) -> tuple[str, bool, str, float]:
    import cv2
    import numpy as np

    video_id, video_path, max_side = args
    out = ROOT / "data" / "processed" / "pose" / f"{video_id}.npz"
    if out.exists():
        return video_id, True, "cached", 0.0
    t0 = time.time()
    try:
        from visionsense.vision.pose_detector import N_POSE, PoseDetector

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        det = PoseDetector(video_mode=True)
        poses, found, i = [], [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            s = max_side / max(h, w)
            if s < 1.0:
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            p, f = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(i * 1000.0 / fps))
            poses.append(p)
            found.append(f)
            i += 1
        cap.release()
        det.close()
        if not poses:
            raise IOError("no frames")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, pose=np.stack(poses).astype(np.float32), present=np.array(found, bool))
        return video_id, True, f"{len(poses)} frames, pose in {np.mean(found):.0%}", time.time() - t0
    except Exception as exc:  # noqa: BLE001
        return video_id, False, str(exc), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "annotations" / "include_manifest.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-side", type=int, default=640)
    args = ap.parse_args()

    from visionsense.training.include_dataset import read_manifest

    entries = [e for e in read_manifest(args.manifest) if e.local_path and Path(e.local_path).exists()]
    print(f"{len(entries)} videos to process with {args.workers} workers")
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_work, (e.video_id, e.local_path, args.max_side)) for e in entries]
        for n, fut in enumerate(as_completed(futs), 1):
            vid, ok, msg, dt = fut.result()
            failures += not ok
            print(f"[{n}/{len(entries)}] {'OK ' if ok else 'ERR'} {vid}: {msg} ({dt:.1f}s)", flush=True)
    print(f"Done. {failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
