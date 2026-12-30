"""Extract MediaPipe hand landmarks from downloaded INCLUDE videos.

Writes one compressed ``<video_id>.npz`` per video to
``data/processed/landmarks``.  Existing files are skipped, so the script can be
interrupted and resumed.  Only landmarks are stored - no frames.

    python scripts/extract_landmarks.py --workers 3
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
    video_id, video_path, max_side = args
    from visionsense.training.preprocessing import LandmarkClip, extract_video_landmarks

    out = Path(ROOT / "data" / "processed" / "landmarks" / f"{video_id}.npz")
    if out.exists():
        return video_id, True, "cached", 0.0
    t0 = time.time()
    try:
        clip = extract_video_landmarks(Path(video_path), max_side=max_side)
        clip.save(out)
        frac = float(clip.present.any(axis=1).mean())
        return video_id, True, f"{clip.n_frames} frames, hands in {frac:.0%}", time.time() - t0
    except Exception as exc:  # noqa: BLE001
        return video_id, False, str(exc), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "annotations" / "include_manifest.csv")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-side", type=int, default=640, help="downscale frames so the longer side is this many px")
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
