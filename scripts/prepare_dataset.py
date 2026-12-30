"""Download (a vocabulary-sized slice of) the INCLUDE ISL dataset.

Examples::

    # list what would be downloaded, fetch nothing
    python scripts/prepare_dataset.py --list

    # default: Greetings + Pronouns (17 signs, ~360 videos, ~5 GB)
    python scripts/prepare_dataset.py

    # a smaller trial run
    python scripts/prepare_dataset.py --max-per-sign 6 --workers 4

The dataset is licensed CC-BY-4.0 (attribution required); the licence and
citation are written to ``data/annotations/DATASET_LICENSE.md``.  Videos are
stored in ``data/raw`` which is git-ignored.  The download is resumable.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionsense.training.include_dataset import (  # noqa: E402
    CATEGORY_PARTS, CITATION, ZENODO_RECORD, assign_groups, download_videos, split_of,
    list_remote_videos, write_manifest,
)

LICENSE_NOTE = f"""# INCLUDE dataset - licence and attribution

* Source: https://zenodo.org/records/{ZENODO_RECORD}
* Licence: **Creative Commons Attribution 4.0 International (CC-BY-4.0)**
  (stated in the Zenodo record metadata).  The Hugging Face mirror
  `manojkumarcs/INCLUDE_Dataset` states no licence of its own.
* Citation: {CITATION}
* The raw videos are NOT redistributed with this project; `data/raw/` is
  git-ignored.  Only derived landmark arrays are used for training.
* The official train/test CSV is linked from Zenodo via a Google-Drive URL that
  returns HTTP 404, so a burst-grouped, time-held-out split is generated instead
  (`scripts/extract_landmarks.py`, `data/annotations/splits.csv`).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", default=["Greetings", "Pronouns"],
                    choices=sorted(CATEGORY_PARTS), help="INCLUDE categories to import")
    ap.add_argument("--signs", nargs="*", default=None,
                    help="optional sign-name filter (case-insensitive substring)")
    ap.add_argument("--max-per-sign", type=int, default=0, help="cap videos per sign (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--list", action="store_true", help="only list, do not download")
    ap.add_argument("--manifest-only", action="store_true",
                    help="do not download; write a manifest of the videos already on disk")
    args = ap.parse_args()

    entries = list_remote_videos(args.categories)
    if args.signs:
        wanted = [s.lower() for s in args.signs]
        entries = [e for e in entries if any(w in e.sign_name.lower() for w in wanted)]
    if args.max_per_sign:
        seen: Counter = Counter()
        kept = []
        for e in sorted(entries, key=lambda x: (x.category, x.sign_name, x.filename)):
            key = (e.category, e.sign_name)
            if seen[key] < args.max_per_sign:
                kept.append(e)
                seen[key] += 1
        entries = kept
    assign_groups(entries)

    per_sign = Counter((e.category, e.sign_name) for e in entries)
    total_gb = sum(e.size_bytes for e in entries) / 1e9
    print(f"{len(entries)} videos, {len(per_sign)} signs, {total_gb:.2f} GB")
    for (cat, name), n in sorted(per_sign.items()):
        print(f"  {cat:<12} {name:<20} {n:>3} videos")
    splits = Counter(split_of(e) for e in entries)
    print(f"take-groups: {len({e.group_id for e in entries})}; split sizes: {dict(splits)}")
    if args.list:
        return 0

    ann = args.data_dir / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    (ann / "DATASET_LICENSE.md").write_text(LICENSE_NOTE, encoding="utf-8")

    if args.manifest_only:
        from visionsense.training.include_dataset import _slug

        raw_root = args.data_dir / "raw" / "INCLUDE"
        have = []
        for e in entries:
            p = raw_root / e.category / _slug(e.sign_name) / e.filename
            if p.exists() and p.stat().st_size == e.size_bytes:
                e.local_path = str(p)
                have.append(e)
        write_manifest(have, ann / "include_manifest.csv")
        print(f"Manifest written for {len(have)}/{len(entries)} videos already on disk.")
        return 0

    t0 = time.time()
    got = {"bytes": 0}

    def progress(n: int, total: int, e) -> None:
        got["bytes"] += e.size_bytes
        rate = got["bytes"] / max(time.time() - t0, 1) / 1e6
        print(f"[{n}/{total}] {e.category}/{e.sign_name}/{e.filename}  (~{rate:.2f} MB/s)", flush=True)

    done = download_videos(entries, args.data_dir / "raw" / "INCLUDE", args.workers, progress=progress)
    write_manifest(done, ann / "include_manifest.csv")
    print(f"Downloaded {len(done)}/{len(entries)} videos. Manifest: {ann / 'include_manifest.csv'}")
    return 0 if len(done) == len(entries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
