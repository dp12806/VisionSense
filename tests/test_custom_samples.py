"""Custom (user-recorded) clips are folded into the train split only (SIMULATED files in tmp_path)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from visionsense.training.preprocessing import LandmarkClip, build_datasets

HEADER = ("video_id,category,sign_number,sign_name,filename,group_id,burst_rank,burst_total,"
          "size_bytes,source_zip,member,local_path")


def _clip(path: Path, x: float) -> None:
    T = 20
    raw = np.zeros((T, 2, 21, 3), np.float32)
    raw[:, 1, :, 0] = x + np.linspace(0, 0.1, T)[:, None]
    raw[:, 1, :, 1] = 0.5 + np.linspace(0, 0.03, 21)[None]
    pres = np.zeros((T, 2), bool)
    pres[:, 1] = True
    LandmarkClip(raw, pres, 25.0, 640, 480).save(path)


def _pose(path: Path) -> None:
    T = 20
    p = np.zeros((T, 13, 3), np.float32)
    p[:, :, :2], p[:, :, 2] = 0.5, 1.0
    p[:, 5, 0], p[:, 6, 0] = 0.43, 0.57
    np.savez_compressed(path, pose=p, present=np.ones(T, bool))


def _setup(tmp_path: Path):
    lm, pd = tmp_path / "lm", tmp_path / "pose"
    lm.mkdir(); pd.mkdir()
    rows = []
    for i, num in enumerate((10, 11, 12, 40, 41, 42, 70, 71, 72)):   # 3 bursts of one sign
        vid = f"greetings__hello__mvi_{num:04d}"
        _clip(lm / f"{vid}.npz", 0.4); _pose(pd / f"{vid}.npz")
        rows.append(f"{vid},Greetings,1,Hello,MVI_{num:04d}.MOV,g,0,0,1,z,m,/x")
    man = tmp_path / "m.csv"
    man.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    cm = tmp_path / "custom.csv"
    with cm.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "sign_name", "signer", "take", "frames", "created"])
        for k, (vid, sign) in enumerate([("custom__hello__me_001", "Hello"), ("custom__hello__me_002", "Hello"),
                                         ("custom__other__me_001", "Unknown sign")]):
            _clip(lm / f"{vid}.npz", 0.6); _pose(pd / f"{vid}.npz")
            w.writerow([vid, sign, "me", k + 1, 20, "2026-01-01"])
    return man, lm, pd, cm


def test_custom_clips_go_to_train_only(tmp_path):
    from visionsense.training.include_dataset import assign_groups, read_manifest

    man, lm, pd, cm = _setup(tmp_path)
    base, base_info = build_datasets(man, lm, 30, None, pose_dir=pd)
    with_c, info = build_datasets(man, lm, 30, None, pose_dir=pd, custom_manifest=cm)
    assert info["custom_clips_in_train"] == 2                    # unknown sign ignored
    assert len(with_c["train"].seq_y) == len(base["train"].seq_y) + 2
    assert len(with_c["validation"].seq_y) == len(base["validation"].seq_y)
    assert len(with_c["test"].seq_y) == len(base["test"].seq_y)
    assert sum(i.startswith("custom__") for i in with_c["train"].seq_ids) == 2
    assert not any(i.startswith("custom__") for s in ("validation", "test") for i in with_c[s].seq_ids)
    assert with_c["train"].seq_X.shape[2] == 179


def test_missing_custom_manifest_changes_nothing(tmp_path):
    man, lm, pd, cm = _setup(tmp_path)
    a, _ = build_datasets(man, lm, 30, None, pose_dir=pd)
    b, info = build_datasets(man, lm, 30, None, pose_dir=pd, custom_manifest=tmp_path / "nope.csv")
    assert info["custom_clips_in_train"] == 0 and len(a["train"].seq_y) == len(b["train"].seq_y)


def test_registered_extra_signs_are_trained_but_unregistered_labels_are_still_ignored(tmp_path):
    """'Namaste'-style signs exist only as the user's own takes; they count only when registered."""
    man, lm, pd, cm = _setup(tmp_path)
    with cm.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for k in range(3):
            vid = f"custom__namaste__me_{k + 1:03d}"
            _clip(lm / f"{vid}.npz", 0.5); _pose(pd / f"{vid}.npz")
            w.writerow([vid, "Namaste", "me", k + 1, 20, "2026-01-01"])
    base, _ = build_datasets(man, lm, 30, None, pose_dir=pd, custom_manifest=cm)
    reg, info = build_datasets(man, lm, 30, None, pose_dir=pd, custom_manifest=cm, extra_signs=["Namaste"])
    assert info["custom_clips_in_train"] == 5                      # 2 'Hello' takes + 3 'Namaste'
    assert "Namaste" in reg["train"].seq_y and "Namaste" not in base["train"].seq_y
    assert "Unknown sign" not in reg["train"].seq_y                # typos / strays stay out
    assert "Namaste" not in reg["validation"].seq_y and "Namaste" not in reg["test"].seq_y


def test_the_shipped_registry_lists_the_five_extra_signs():
    import json
    from pathlib import Path

    reg = json.loads((Path(__file__).resolve().parents[1] / "data" / "annotations" / "custom_signs.json")
                     .read_text(encoding="utf-8"))
    assert [x["name"] for x in reg] == ["Namaste", "Hug", "Thumbs up", "Good luck", "Okay"]
    assert all(x["description"] for x in reg)
