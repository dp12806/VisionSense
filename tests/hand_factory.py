"""Synthetic hands for tests.

These are **simulated** landmark sets built from a simple planar hand model
(wrist at the bottom, fingers pointing up the image).  They exercise the
geometry code deterministically; they say nothing about real-camera accuracy.
Live-hardware checks are in ``scripts/live_check.py`` and are labelled as such.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from visionsense.vision.hand_detector import HandData, HandLandmark

# (mcp_x, segment lengths) for index, middle, ring, pinky
_FINGERS = [(0.45, (0.045, 0.030, 0.025)), (0.50, (0.050, 0.032, 0.026)),
            (0.55, (0.046, 0.030, 0.025)), (0.60, (0.038, 0.024, 0.020))]
WRIST = (0.50, 0.80)
MCP_Y = 0.65


def _rot(v: Tuple[float, float], deg: float) -> Tuple[float, float]:
    a = math.radians(deg)
    return (v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a))


def _finger(mcp: Tuple[float, float], lens: Tuple[float, float, float], bend: float):
    """MCP, PIP, DIP, TIP for a finger bent by *bend* degrees per joint."""
    u = (0.0, -1.0)
    pip = (mcp[0] + u[0] * lens[0], mcp[1] + u[1] * lens[0])
    d2 = _rot(u, -bend)
    dip = (pip[0] + d2[0] * lens[1], pip[1] + d2[1] * lens[1])
    d3 = _rot(u, -2 * bend)
    tip = (dip[0] + d3[0] * lens[2], dip[1] + d3[1] * lens[2])
    return [mcp, pip, dip, tip]


def make_hand(
    extended: Tuple[bool, bool, bool, bool, bool] = (False, True, False, False, False),
    pinch: bool = False,
    handedness: str = "Right",
    offset: Tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
) -> HandData:
    """Build a hand.  ``extended`` = (thumb, index, middle, ring, pinky)."""
    pts: List[Tuple[float, float]] = [WRIST]
    # thumb: CMC, MCP, IP, TIP
    if extended[0]:
        thumb = [(0.44, 0.78), (0.40, 0.74), (0.36, 0.70), (0.32, 0.66)]
    else:
        thumb = [(0.44, 0.78), (0.45, 0.74), (0.46, 0.71), (0.47, 0.69)]
    pts += thumb
    finger_pts = []
    for i, (mx, lens) in enumerate(_FINGERS):
        bend = 0.0 if extended[i + 1] else 70.0
        finger_pts.append(_finger((mx, MCP_Y), lens, bend))
    if pinch:
        # Index finger flexed so its tip meets the thumb tip.
        finger_pts[0] = _finger((0.45, MCP_Y), _FINGERS[0][1], 55.0)
        tip = finger_pts[0][3]
        pts[4] = (tip[0] - 0.008, tip[1] + 0.006)
    for fp in finger_pts:
        pts += fp
    arr = np.array(pts, dtype=float)
    centre = np.array(WRIST)
    arr = (arr - centre) * scale + centre + np.array(offset)
    lms = [HandLandmark(float(x), float(y), 0.0) for x, y in arr]
    return HandData(landmarks=lms, handedness=handedness, confidence=0.99)


def open_palm(**kw) -> HandData:
    return make_hand((True, True, True, True, True), **kw)


def fist(**kw) -> HandData:
    return make_hand((False, False, False, False, False), **kw)


def point(**kw) -> HandData:
    return make_hand((False, True, False, False, False), **kw)


def two_fingers(**kw) -> HandData:
    return make_hand((False, True, True, False, False), **kw)


def pinch_hand(**kw) -> HandData:
    return make_hand((False, True, False, False, False), pinch=True, **kw)


POSES: Dict[str, callable] = {
    "open_palm": open_palm, "fist": fist, "point": point,
    "two_fingers": two_fingers, "pinch": pinch_hand,
}
