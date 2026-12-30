"""Hand landmark visualisation utilities using OpenCV drawing primitives.

All functions operate **in-place** on the supplied BGR frame (unless
otherwise noted) and also return the frame for chaining convenience.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from visionsense.vision.hand_detector import HandData

# ======================================================================
# MediaPipe hand connections (pairs of landmark indices)
# ======================================================================
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (0, 9), (9, 10), (10, 11), (11, 12),  # 0→9 via 5→9 is optional; keeping wrist→MCP
    # Ring finger
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm connections
    (5, 9), (9, 13), (13, 17),
]

# Fingertip landmark indices for colour-coding.
FINGERTIP_INDICES: List[int] = [4, 8, 12, 16, 20]

# Distinct colours (BGR) for each fingertip.
FINGERTIP_COLORS: List[Tuple[int, int, int]] = [
    (0, 0, 255),    # Thumb  – red
    (0, 165, 255),  # Index  – orange
    (0, 255, 255),  # Middle – yellow
    (0, 255, 0),    # Ring   – green
    (255, 0, 0),    # Pinky  – blue
]

# Default landmark / connection colours.
DEFAULT_LANDMARK_COLOR: Tuple[int, int, int] = (255, 255, 255)
DEFAULT_CONNECTION_COLOR: Tuple[int, int, int] = (200, 200, 200)


def _pixel_coords(
    hand: HandData,
    idx: int,
    width: int,
    height: int,
) -> Tuple[int, int]:
    """Convert a normalised landmark to pixel coordinates.

    Args:
        hand: Hand detection result.
        idx: Landmark index (0-20).
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        ``(x, y)`` pixel coordinate tuple.
    """
    lm = hand.landmarks[idx]
    return int(lm.x * width), int(lm.y * height)


# ======================================================================
# Public drawing functions
# ======================================================================

def draw_hand_landmarks(
    frame: NDArray[np.uint8],
    hand: HandData,
    color: Optional[Tuple[int, int, int]] = None,
    connection_color: Optional[Tuple[int, int, int]] = None,
    landmark_radius: int = 4,
    connection_thickness: int = 2,
) -> NDArray[np.uint8]:
    """Draw the 21 hand landmarks and their connections on *frame*.

    Fingertips are drawn in distinct colours unless *color* overrides them.

    Args:
        frame: BGR image (modified in-place).
        hand: Detection result for one hand.
        color: Override colour for all landmarks.  ``None`` uses the
            default white with coloured fingertips.
        connection_color: Override colour for connection lines.
        landmark_radius: Circle radius for each landmark.
        connection_thickness: Line thickness for connections.

    Returns:
        The same *frame* array (for chaining).
    """
    h, w = frame.shape[:2]
    conn_col = connection_color or DEFAULT_CONNECTION_COLOR

    # Draw connections first (underneath landmarks).
    for start_idx, end_idx in HAND_CONNECTIONS:
        pt1 = _pixel_coords(hand, start_idx, w, h)
        pt2 = _pixel_coords(hand, end_idx, w, h)
        cv2.line(frame, pt1, pt2, conn_col, connection_thickness, cv2.LINE_AA)

    # Draw landmarks.
    for idx in range(21):
        pt = _pixel_coords(hand, idx, w, h)

        if color is not None:
            col = color
        elif idx in FINGERTIP_INDICES:
            tip_order = FINGERTIP_INDICES.index(idx)
            col = FINGERTIP_COLORS[tip_order]
        else:
            col = DEFAULT_LANDMARK_COLOR

        cv2.circle(frame, pt, landmark_radius, col, cv2.FILLED, cv2.LINE_AA)

    return frame


def draw_hand_bbox(
    frame: NDArray[np.uint8],
    hand: HandData,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    padding: int = 20,
) -> NDArray[np.uint8]:
    """Draw an axis-aligned bounding box around the detected hand.

    Args:
        frame: BGR image (modified in-place).
        hand: Detection result for one hand.
        color: Box colour in BGR.
        thickness: Line thickness.
        padding: Extra pixels added around the tight bounding box.

    Returns:
        The same *frame* array.
    """
    h, w = frame.shape[:2]

    xs = [int(lm.x * w) for lm in hand.landmarks]
    ys = [int(lm.y * h) for lm in hand.landmarks]

    x_min = max(min(xs) - padding, 0)
    y_min = max(min(ys) - padding, 0)
    x_max = min(max(xs) + padding, w - 1)
    y_max = min(max(ys) + padding, h - 1)

    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, thickness)
    return frame


def draw_info_overlay(
    frame: NDArray[np.uint8],
    text_lines: Sequence[str],
    position: Tuple[int, int] = (10, 10),
    font_scale: float = 0.55,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    bg_alpha: float = 0.55,
    line_spacing: int = 24,
    padding: int = 8,
) -> NDArray[np.uint8]:
    """Draw a semi-transparent info box with multiple text lines.

    Args:
        frame: BGR image (modified in-place).
        text_lines: Strings to render, one per row.
        position: ``(x, y)`` of the top-left corner.
        font_scale: OpenCV font scale.
        color: Text colour in BGR.
        bg_color: Background fill colour.
        bg_alpha: Opacity of the background (0 = transparent, 1 = opaque).
        line_spacing: Vertical pixels between lines.
        padding: Pixels of padding inside the box.

    Returns:
        The same *frame* array.
    """
    if not text_lines:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    x0, y0 = position

    # Compute bounding box for all lines.
    max_width = 0
    total_height = 0
    for line in text_lines:
        (tw, th), _ = cv2.getTextSize(line, font, font_scale, 1)
        max_width = max(max_width, tw)
        total_height += line_spacing

    box_w = max_width + 2 * padding
    box_h = total_height + 2 * padding

    # Draw semi-transparent rectangle.
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x0, y0),
        (x0 + box_w, y0 + box_h),
        bg_color,
        cv2.FILLED,
    )
    cv2.addWeighted(overlay, bg_alpha, frame, 1.0 - bg_alpha, 0, frame)

    # Draw text.
    for i, line in enumerate(text_lines):
        text_y = y0 + padding + (i + 1) * line_spacing
        cv2.putText(
            frame, line, (x0 + padding, text_y),
            font, font_scale, color, 1, cv2.LINE_AA,
        )

    return frame


def draw_fps(
    frame: NDArray[np.uint8],
    fps: float,
    position: Tuple[int, int] = (10, 30),
    font_scale: float = 0.7,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> NDArray[np.uint8]:
    """Draw an FPS counter on *frame*.

    Args:
        frame: BGR image (modified in-place).
        fps: Frames-per-second value.
        position: ``(x, y)`` for the text origin.
        font_scale: OpenCV font scale.
        color: Text colour in BGR.
        thickness: Text stroke thickness.

    Returns:
        The same *frame* array.
    """
    text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, text, position,
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA,
    )
    return frame
