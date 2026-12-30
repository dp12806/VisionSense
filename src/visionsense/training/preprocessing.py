"""Video -> landmarks -> model-ready datasets.

Pipeline (each stage is idempotent and cached on disk):

1. :func:`extract_video_landmarks` runs the MediaPipe Hand Landmarker over a
   video and stores raw landmarks ``(T, 2, 21, 3)`` + presence ``(T, 2)``.
2. :func:`build_datasets` converts clips into

   * **sequence** samples ``(seq_len, 140)`` for the dynamic LSTM / GRU, and
   * **static** samples ``(n_frames, 170)`` taken from the held part of signs
     whose measured motion is low,

   using the take-group split from :func:`include_dataset.split_of`.  Frames
   are never shuffled across splits: a video belongs to exactly one split, so
   adjacent frames of one video cannot leak between train and test.

The raw videos are only read here; no frame is ever written to disk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from visionsense.training.include_dataset import VideoEntry, read_manifest, split_of
from visionsense.utils.logger import get_logger
from visionsense.vision.feature_extractor import (
    SEQ_FEATURE_DIM, SEQ_FEATURE_DIM_POSE, active_segment, build_sequence, fill_gaps, motion_score,
)
from visionsense.vision.hand_detector import HandDetector
from visionsense.vision.landmark_extractor import (
    LEFT_SLOT, RIGHT_SLOT, STATIC_FEATURE_DIM, LandmarkExtractor, assign_slots,
    hands_to_raw, raw_to_hand, static_frame_features,
)

logger = get_logger(__name__)

SPLITS = ("train", "validation", "test")


@dataclass
class LandmarkClip:
    """Raw landmark track of one video."""

    raw: NDArray[np.float32]          # (T, 2, 21, 3)
    present: NDArray[np.bool_]        # (T, 2)
    fps: float
    width: int
    height: int

    @property
    def n_frames(self) -> int:
        return int(self.raw.shape[0])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, raw=self.raw, present=self.present,
            meta=np.array([self.fps, self.width, self.height], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> "LandmarkClip":
        with np.load(path) as z:
            fps, w, h = z["meta"].tolist()
            return cls(z["raw"], z["present"], float(fps), int(w), int(h))


def extract_video_landmarks(
    video_path: Path,
    detector: Optional[HandDetector] = None,
    max_side: int = 640,
) -> LandmarkClip:
    """Run hand detection over every frame of *video_path*.

    Frames are processed un-mirrored, exactly like the live camera path, so
    handedness / coordinates mean the same thing in training and at runtime.
    A fresh detector is created per video when none is supplied so tracking
    state never leaks between clips.

    Raises:
        IOError: if the video cannot be opened or contains no frames.
    """
    own = detector is None
    detector = detector or HandDetector(max_num_hands=2, video_mode=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    raws: List[NDArray[np.float32]] = []
    pres: List[NDArray[np.bool_]] = []
    width = height = 0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            scale = max_side / max(height, width)
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = detector.detect(rgb, timestamp_ms=int(idx * 1000.0 / fps))
            raw, present = hands_to_raw(assign_slots(hands))
            raws.append(raw)
            pres.append(present)
            idx += 1
    finally:
        cap.release()
        if own:
            detector.close()
    if not raws:
        raise IOError(f"Video has no readable frames: {video_path}")
    return LandmarkClip(np.stack(raws), np.stack(pres), float(fps), width, height)


# ----------------------------------------------------------------------
# Dataset assembly
# ----------------------------------------------------------------------

@dataclass
class DatasetBundle:
    """Arrays for one split."""

    seq_X: NDArray[np.float32]                       # (N, L, 140)
    seq_y: List[str]
    seq_ids: List[str]                               # video id per sequence
    static_X: NDArray[np.float32]                    # (M, 170)
    static_y: List[str]
    static_ids: List[str]                            # video id per frame


def static_frames(clip: LandmarkClip, max_frames: int = 24) -> NDArray[np.float32]:
    """Per-frame pose features from the central (held) part of a clip."""
    raw, present = fill_gaps(clip.raw, clip.present)
    start, end = active_segment(present)
    if end - start < 3:
        return np.zeros((0, STATIC_FEATURE_DIM), dtype=np.float32)
    # Central 60 % of the active segment avoids the raise / lower transitions.
    n = end - start
    lo, hi = start + int(0.2 * n), end - int(0.2 * n)
    idx = np.linspace(lo, max(lo, hi - 1), num=min(max_frames, max(hi - lo, 1))).astype(int)
    extractor = LandmarkExtractor()
    out = []
    for t in idx:
        slots = [raw_to_hand(raw[t, s], s) if present[t, s] else None for s in (LEFT_SLOT, RIGHT_SLOT)]
        if any(slots):
            out.append(static_frame_features(slots, extractor))
    return np.stack(out) if out else np.zeros((0, STATIC_FEATURE_DIM), dtype=np.float32)


def sign_label(entry: VideoEntry) -> str:
    """Class label used by the models, e.g. ``"Hello"``."""
    return entry.sign_name


def compute_motion_table(
    entries: Sequence[VideoEntry], landmark_dir: Path
) -> Dict[str, float]:
    """Median motion score per sign over all videos with cached landmarks."""
    by_sign: Dict[str, List[float]] = {}
    for e in entries:
        p = landmark_dir / f"{e.video_id}.npz"
        if not p.exists():
            continue
        clip = LandmarkClip.load(p)
        by_sign.setdefault(sign_label(e), []).append(motion_score(clip.raw, clip.present))
    return {k: float(np.median(v)) for k, v in by_sign.items()}


def build_datasets(
    manifest_path: Path,
    landmark_dir: Path,
    seq_len: int = 30,
    static_signs: Optional[Sequence[str]] = None,
    min_hand_frames: int = 6,
    pose_dir: Optional[Path] = None,
    custom_manifest: Optional[Path] = None,
    extra_signs: Sequence[str] = (),
) -> Tuple[Dict[str, DatasetBundle], Dict[str, object]]:
    """Assemble per-split arrays from cached landmark clips.

    Args:
        manifest_path: CSV from ``prepare_dataset.py``.
        landmark_dir: Directory of ``<video_id>.npz`` clips.
        seq_len: Frames per sequence sample (configurable).
        static_signs: Signs whose frames feed the static dataset.  ``None``
            means no static samples.
        min_hand_frames: Clips with fewer active frames are skipped and listed
            in the returned info (e.g. the hand was never detected).
        pose_dir: Directory of ``<video_id>.npz`` pose clips (``scripts/extract_pose.py``).
            When given, sequences gain the 39 body-relative channels (179-D); clips
            without a pose file are listed under ``missing_pose`` and skipped.
        custom_manifest: ``custom_manifest.csv`` written by ``scripts/collect_sign_samples.py``
            (the user's own consented recordings).  These clips are added to the
            **train split only**, so the held-out INCLUDE validation / test clips never
            mix with them; signs not in the manifest vocabulary (or in ``extra_signs``, the signs
            registered in ``data/annotations/custom_signs.json`` that exist only as the user's own
            recordings) are ignored.

    Returns:
        ``(bundles, info)`` where ``info`` records split sizes and skipped
        videos for the report.
    """
    entries = read_manifest(manifest_path)
    static_set = set(static_signs or [])
    parts: Dict[str, Dict[str, list]] = {
        s: dict(seq_X=[], seq_y=[], seq_ids=[], st_X=[], st_y=[], st_ids=[]) for s in SPLITS
    }
    skipped: List[str] = []
    missing: List[str] = []
    missing_pose: List[str] = []

    for e in entries:
        p = landmark_dir / f"{e.video_id}.npz"
        if not p.exists():
            missing.append(e.video_id)
            continue
        clip = LandmarkClip.load(p)
        split = split_of(e)
        label = sign_label(e)
        pose = pose_present = None
        if pose_dir is not None:
            pp = pose_dir / f"{e.video_id}.npz"
            if not pp.exists():
                missing_pose.append(e.video_id)
                continue
            with np.load(pp) as z:
                pose, pose_present = z["pose"], z["present"]
            if len(pose) != clip.n_frames:        # frame-count drift between passes: realign
                idx = np.linspace(0, len(pose) - 1, clip.n_frames).round().astype(int)
                pose, pose_present = pose[idx], pose_present[idx]
        try:
            seq = build_sequence(clip.raw, clip.present, length=seq_len, fps=clip.fps,
                                 pose=pose, pose_present=pose_present)
        except ValueError:
            skipped.append(e.video_id)
            continue
        start, end = active_segment(fill_gaps(clip.raw, clip.present)[1])
        if end - start < min_hand_frames:
            skipped.append(e.video_id)
            continue
        d = parts[split]
        d["seq_X"].append(seq)
        d["seq_y"].append(label)
        d["seq_ids"].append(e.video_id)
        if label in static_set:
            frames = static_frames(clip)
            for f in frames:
                d["st_X"].append(f)
                d["st_y"].append(label)
                d["st_ids"].append(e.video_id)

    n_custom = 0
    if custom_manifest is not None and Path(custom_manifest).exists():
        import csv

        known = {sign_label(e) for e in entries} | set(extra_signs)
        with Path(custom_manifest).open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            vid, label = r["video_id"], r["sign_name"]
            p = landmark_dir / f"{vid}.npz"
            if label not in known or not p.exists():
                missing.append(vid)
                continue
            clip = LandmarkClip.load(p)
            pose = pose_present = None
            if pose_dir is not None:
                pp = pose_dir / f"{vid}.npz"
                if not pp.exists():
                    missing_pose.append(vid)
                    continue
                with np.load(pp) as z:
                    pose, pose_present = z["pose"], z["present"]
            try:
                seq = build_sequence(clip.raw, clip.present, length=seq_len, fps=clip.fps,
                                     pose=pose, pose_present=pose_present)
            except ValueError:
                skipped.append(vid)
                continue
            d = parts["train"]
            d["seq_X"].append(seq); d["seq_y"].append(label); d["seq_ids"].append(vid)
            n_custom += 1

    bundles: Dict[str, DatasetBundle] = {}
    for s, d in parts.items():
        bundles[s] = DatasetBundle(
            seq_X=np.stack(d["seq_X"]).astype(np.float32) if d["seq_X"]
            else np.zeros((0, seq_len, SEQ_FEATURE_DIM_POSE if pose_dir else SEQ_FEATURE_DIM),
                          dtype=np.float32),
            seq_y=d["seq_y"], seq_ids=d["seq_ids"],
            static_X=np.stack(d["st_X"]).astype(np.float32) if d["st_X"]
            else np.zeros((0, STATIC_FEATURE_DIM), dtype=np.float32),
            static_y=d["st_y"], static_ids=d["st_ids"],
        )
    info = {
        "seq_len": seq_len,
        "sequence_counts": {s: len(b.seq_y) for s, b in bundles.items()},
        "static_frame_counts": {s: len(b.static_y) for s, b in bundles.items()},
        "static_signs": sorted(static_set),
        "skipped_no_hands": skipped,
        "missing_landmarks": missing,
        "pose_features": pose_dir is not None,
        "custom_clips_in_train": n_custom,
        "missing_pose": missing_pose,
    }
    return bundles, info


def save_bundles(bundles: Dict[str, DatasetBundle], info: Dict[str, object], data_dir: Path) -> None:
    """Write bundles to ``data/{train,validation,test}/`` as ``.npz`` + a JSON info file."""
    for s, b in bundles.items():
        d = data_dir / s
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            d / "dataset.npz",
            seq_X=b.seq_X, seq_y=np.array(b.seq_y), seq_ids=np.array(b.seq_ids),
            static_X=b.static_X, static_y=np.array(b.static_y), static_ids=np.array(b.static_ids),
        )
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)
    (data_dir / "processed" / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_bundles(data_dir: Path) -> Dict[str, DatasetBundle]:
    """Load bundles written by :func:`save_bundles`.

    Raises:
        FileNotFoundError: if the datasets have not been built yet.
    """
    out: Dict[str, DatasetBundle] = {}
    for s in SPLITS:
        p = data_dir / s / "dataset.npz"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run scripts/prepare_dataset.py, "
                "scripts/extract_landmarks.py and scripts/train_models.py --build first."
            )
        with np.load(p) as z:
            out[s] = DatasetBundle(
                z["seq_X"], z["seq_y"].tolist(), z["seq_ids"].tolist(),
                z["static_X"], z["static_y"].tolist(), z["static_ids"].tolist(),
            )
    return out
