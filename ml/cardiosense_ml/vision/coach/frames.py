"""The coach model's two inputs, from any camera frame. The browser builds the same two (src/lib/coach/frames.ts); a
shared fixture keeps the geometry identical.

- `frame`: the whole picture letterboxed into 320 x 320 RGB (grey 114 around it): layout, outline, glare, shadow.
- `detail`: six 96 x 96 luminance patches from fixed places in the middle of the picture, taken at the scale where
  the picture's longer side is 1600 px, laid out 3 x 2 (288 x 192): blur, moire and compression, which a 320 px
  picture cannot show. Whether it earns its place is decided by the pre-registered rule (job_coach_train.py).
"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = 320
PAD = 114
PATCH = 96
DETAIL_SIDE = 1600
PATCH_X = (0.28, 0.50, 0.72)
PATCH_Y = (0.40, 0.65)
LUMA = (0.299, 0.587, 0.114)


def letterbox(w: int, h: int, size: int = SIZE) -> tuple[float, int, int, int, int]:
    """(scale, drawn width, drawn height, left, top) of a w x h picture inside the square."""
    s = size / max(w, h)
    dw, dh = max(1, int(np.floor(w * s + 0.5))), max(1, int(np.floor(h * s + 0.5)))
    return s, dw, dh, (size - dw) // 2, (size - dh) // 2


def frame_input(rgb: np.ndarray, interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    h, w = rgb.shape[:2]
    _, dw, dh, x, y = letterbox(w, h)
    out = np.full((SIZE, SIZE, 3), PAD, np.uint8)
    out[y:y + dh, x:x + dw] = cv2.resize(rgb, (dw, dh), interpolation=interpolation)
    return out


def patch_windows(w: int, h: int) -> list[tuple[float, float, float]]:
    """(left, top, side) in picture pixels of each detail patch, row by row; kept inside the picture."""
    side = min(PATCH * max(w, h) / DETAIL_SIDE, w, h)
    return [(min(max(fx * w - side / 2, 0.0), w - side), min(max(fy * h - side / 2, 0.0), h - side), side)
            for fy in PATCH_Y for fx in PATCH_X]


def detail_input(rgb: np.ndarray) -> np.ndarray:
    """[192, 288] uint8 luminance."""
    h, w = rgb.shape[:2]
    out = np.zeros((2 * PATCH, 3 * PATCH), np.uint8)
    for i, (x, y, side) in enumerate(patch_windows(w, h)):
        crop = rgb[int(y):int(np.ceil(y + side)), int(x):int(np.ceil(x + side))].astype(np.float32)
        g = crop @ np.array(LUMA, np.float32)
        g = cv2.resize(g, (PATCH, PATCH), interpolation=cv2.INTER_AREA if side >= PATCH else cv2.INTER_LINEAR)
        r, c = divmod(i, 3)
        out[r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH] = np.clip(g + 0.5, 0, 255)
    return out


def to_input_coords(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    """Picture pixels -> fractions of the 320 square."""
    s, _, _, x, y = letterbox(w, h)
    return (np.asarray(pts, np.float64) * s + [x, y]) / SIZE
