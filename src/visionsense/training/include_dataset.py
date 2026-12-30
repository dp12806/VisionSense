"""Selective importer for the INCLUDE Indian Sign Language dataset.

Dataset facts (verified against the Zenodo record, 2026-10-30):

* Title:   INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition
* Source:  https://zenodo.org/records/4010759  (DOI 10.1145/3394171.3413528)
* Licence: Creative Commons Attribution 4.0 (CC-BY-4.0) - attribution required.
* Content: 4,292 videos, 263 isolated word signs, 15 categories, recorded with
  deaf students of St. Louis School for the Deaf, Adyar, Chennai.  One video
  contains exactly one isolated sign (single or two handed, upper-body view).
* Official train/test CSV: published only as a Google-Drive link that now
  returns HTTP 404, so it cannot be used.  :func:`assign_groups` builds a
  *burst-grouped, time-held-out* split instead (see its docstring and the README).

The archives are ~1-2 GB zip parts (56 GB in total).  Instead of downloading
them wholesale, :func:`download_videos` reads the remote zip directory and
fetches only the requested videos with HTTP range requests.
"""

from __future__ import annotations

import csv
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from visionsense.training.remote_zip import open_remote_zip
from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

ZENODO_RECORD = "4010759"
ZENODO_URL = "https://zenodo.org/api/records/{rec}/files/{name}/content"
CITATION = (
    "Sridhar, A., Ganesan, R. G., Kumar, P., Khapra, M. (2020). INCLUDE: A Large "
    "Scale Dataset for Indian Sign Language Recognition. Proc. 28th ACM "
    "International Conference on Multimedia. doi:10.1145/3394171.3413528"
)

#: Number of zip parts per category on Zenodo.
CATEGORY_PARTS: Dict[str, int] = {
    "Adjectives": 8, "Animals": 2, "Clothes": 2, "Colours": 2,
    "Days_and_Time": 3, "Electronics": 2, "Greetings": 2, "Home": 4,
    "Jobs": 2, "Means_of_Transportation": 2, "People": 5, "Places": 4,
    "Pronouns": 2, "Seasons": 1, "Society": 3,
}

MANIFEST_FIELDS = [
    "video_id", "category", "sign_number", "sign_name", "filename",
    "group_id", "burst_rank", "burst_total", "size_bytes", "source_zip",
    "member", "local_path",
]

_VIDEO_EXT = (".mov", ".mp4", ".avi", ".mkv")


@dataclass
class VideoEntry:
    """One video listed in a remote archive."""

    video_id: str
    category: str
    sign_number: str
    sign_name: str
    filename: str
    size_bytes: int
    source_zip: str
    member: str
    group_id: str = ""
    burst_rank: int = 0      # 0 = earliest burst of this sign in the recording order
    burst_total: int = 1     # number of bursts recorded for this sign
    local_path: str = ""


def _parse_sign_dir(dirname: str) -> tuple[str, str]:
    """Split ``"53. Good evening"`` into ``("53", "Good evening")``."""
    match = re.match(r"^\s*(\w+)\.\s*(.+?)\s*$", dirname)
    if match:
        return match.group(1), match.group(2)
    return "", dirname.strip()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def list_remote_videos(
    categories: Sequence[str], record: str = ZENODO_RECORD
) -> List[VideoEntry]:
    """List every video of *categories* by reading the remote zip directories.

    Only the zip central directories are fetched (a few KB each).
    """
    entries: List[VideoEntry] = []
    for cat in categories:
        if cat not in CATEGORY_PARTS:
            raise ValueError(f"Unknown category '{cat}'. Valid: {sorted(CATEGORY_PARTS)}")
        parts = CATEGORY_PARTS[cat]
        for i in range(1, parts + 1):
            zip_name = f"{cat}_{i}of{parts}.zip"
            logger.info("Listing %s", zip_name)
            with open_remote_zip(ZENODO_URL.format(rec=record, name=zip_name)) as zf:
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(_VIDEO_EXT):
                        continue
                    pieces = info.filename.split("/")
                    if len(pieces) < 3:
                        continue
                    number, name = _parse_sign_dir(pieces[-2])
                    sign_slug = _slug(name)
                    stem = Path(pieces[-1]).stem
                    entries.append(
                        VideoEntry(
                            video_id=f"{cat.lower()}__{sign_slug}__{_slug(stem)}",
                            category=cat,
                            sign_number=number,
                            sign_name=name,
                            filename=pieces[-1],
                            size_bytes=info.file_size,
                            source_zip=zip_name,
                            member=info.filename,
                        )
                    )
    return entries


def assign_groups(entries: Iterable[VideoEntry], gap: int = 3) -> None:
    """Assign take-group (``group_id``) and chronological rank to each video.

    The dataset ships no signer identifiers.  File names are a single camera
    counter (``MVI_9940.MOV``; it wraps 9999 -> 0001) shared by all signs, and
    every sign was recorded in several *bursts* of 3-4 consecutive takes.
    Consecutive takes are near duplicates (same signer, pose, lighting), so
    they must never straddle a train/test boundary.

    For each sign the counter values are placed on a linear timeline, clustered
    into bursts (a jump larger than *gap* starts a new burst) and ranked in
    recording order.  :func:`split_of` then holds out the **latest** burst of
    every sign for testing and the one before it for validation.  This is a
    take-group, time-held-out split - the closest available proxy because
    signer ids are not published.  It is **not** guaranteed signer-independent
    and results must be described that way.
    """
    by_sign: Dict[tuple, List[tuple]] = {}
    for e in entries:
        digits = re.search(r"(\d+)", e.filename)
        num = int(digits.group(1)) % 10000 if digits else 0
        t = num - 10000 if num >= 5000 else num  # unwrap the camera counter
        by_sign.setdefault((e.category, e.sign_name), []).append((t, e))

    for (cat, sign), items in by_sign.items():
        items.sort(key=lambda x: x[0])
        burst = 0
        prev = items[0][0]
        for t, e in items:
            if t - prev > gap:
                burst += 1
            prev = t
            e.burst_rank = burst
            e.group_id = f"{cat.lower()}__{_slug(sign)}__b{burst}"
        for _, e in items:
            e.burst_total = burst + 1


def split_of(entry: VideoEntry) -> str:
    """Return ``"train"``, ``"validation"`` or ``"test"`` for *entry*.

    Latest burst -> test, second-latest -> validation, rest -> train.  Signs
    with fewer than three bursts keep everything but the last burst for
    training.
    """
    last = entry.burst_total - 1
    if entry.burst_total >= 2 and entry.burst_rank == last:
        return "test"
    if entry.burst_total >= 3 and entry.burst_rank == last - 1:
        return "validation"
    return "train"


def write_manifest(entries: Iterable[VideoEntry], path: Path) -> None:
    """Write entries to a CSV manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for e in entries:
            row = asdict(e)
            writer.writerow({k: row[k] for k in MANIFEST_FIELDS})


def read_manifest(path: Path) -> List[VideoEntry]:
    """Read a manifest written by :func:`write_manifest`."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [
        VideoEntry(
            video_id=r["video_id"], category=r["category"],
            sign_number=r["sign_number"], sign_name=r["sign_name"],
            filename=r["filename"], size_bytes=int(r["size_bytes"]),
            source_zip=r["source_zip"], member=r["member"],
            group_id=r["group_id"], burst_rank=int(r["burst_rank"]),
            burst_total=int(r["burst_total"]), local_path=r["local_path"],
        )
        for r in rows
    ]


# ----------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------

_tls = threading.local()


def _zip_for(zip_name: str, record: str):
    cache = getattr(_tls, "zips", None)
    if cache is None:
        cache = _tls.zips = {}
    if zip_name not in cache:
        cache[zip_name] = open_remote_zip(ZENODO_URL.format(rec=record, name=zip_name))
    return cache[zip_name]


def _download_one(entry: VideoEntry, raw_root: Path, record: str, retries: int = 5) -> Path:
    dest = raw_root / entry.category / _slug(entry.sign_name) / entry.filename
    if dest.exists() and dest.stat().st_size == entry.size_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            zf = _zip_for(entry.source_zip, record)
            with zf.open(entry.member) as src, open(tmp, "wb") as out:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.stat().st_size != entry.size_bytes:
                raise IOError("size mismatch after download")
            tmp.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            last = exc
            _tls.zips = {}  # force re-open of the remote archive
            time.sleep(min(2 ** attempt, 30))
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {entry.member}: {last}")


def download_videos(
    entries: Sequence[VideoEntry],
    raw_root: Path,
    workers: int = 4,
    record: str = ZENODO_RECORD,
    progress: Optional[Callable[[int, int, VideoEntry], None]] = None,
) -> List[VideoEntry]:
    """Download *entries* into ``raw_root`` (resumable; existing files are kept).

    Returns the entries that were fetched successfully, with ``local_path`` set.
    """
    done: List[VideoEntry] = []
    failed: List[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, e, raw_root, record): e for e in entries}
        for n, fut in enumerate(as_completed(futures), 1):
            entry = futures[fut]
            try:
                entry.local_path = str(fut.result())
                done.append(entry)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{entry.member}: {exc}")
                logger.error("Download failed: %s", exc)
            if progress:
                progress(n, len(entries), entry)
    if failed:
        logger.warning("%d download(s) failed; re-run to retry.", len(failed))
    return done
