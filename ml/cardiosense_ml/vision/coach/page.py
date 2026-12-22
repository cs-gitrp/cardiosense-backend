"""Draw a 12-lead ECG page whose signal and lead positions are known, in the look of several kinds of machine.

Everything is laid out in millimetres at the standard 10 mm/mV and the layout's own paper speed (25 mm/s; the
two-page 6x1 printouts 50 mm/s), then drawn at PX_PER_MM. Looks (all drawn here; no third-party image is copied):
a full-page grid with an empty top half (GE-like), a header block over a grid (most cart machines), a grid panel
inside a white page (reports), and pale thermal paper. ECG-Image-Kit (BSD-3) was not used: it draws only the 3x4
page, and it does not say where each lead ended up, which this model has to learn.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ...io.ecg import LEADS
from .layouts import LAYOUTS, Layout

PX_PER_MM = 9.0
_SH = 4                       # cv2 sub-pixel bits
PAPERS = {"a4": (297.0, 210.0), "letter": (279.4, 215.9), "thermal": (290.0, 215.0)}
GRIDS = {  # (major, minor) line colours, RGB
    "red": ((222, 110, 110), (246, 200, 200)), "pink": ((236, 150, 170), (250, 218, 226)),
    "orange": ((232, 150, 96), (250, 218, 196)), "green": ((110, 180, 140), (196, 228, 208)),
    "blue": ((120, 150, 214), (206, 218, 242)), "grey": ((130, 130, 130), (208, 208, 208)),
    "black": ((60, 60, 60), (170, 170, 170)), "faint": ((240, 190, 190), (250, 228, 228)),
}
_FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX_SMALL)
_WORDS = ("Name", "ID", "Age", "Sex", "Date", "Vent. rate", "PR interval", "QRS duration", "QT/QTc", "P-R-T axes",
          "Normal sinus rhythm", "Abnormal ECG", "Unconfirmed", "Left axis deviation", "Nonspecific T wave",
          "Referred by", "Technician", "Room", "Ward", "Sinus bradycardia", "Otherwise normal", "Hospital", "bpm", "ms")


@dataclass
class Page:
    rgb: np.ndarray              # [H, W, 3] uint8
    layout_name: str
    layout: Layout
    block: np.ndarray            # [4, 2] px: corners of the 12-lead block, upright order TL, TR, BR, BL
    style: dict = field(default_factory=dict)


def _line(im, pts, colour, width_px: float) -> None:
    p = np.round(np.asarray(pts, np.float64) * (1 << _SH)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(im, [p], False, colour, max(1, int(round(width_px))), cv2.LINE_AA, _SH)


def _text(im, s: str, x: float, y: float, mm: float, colour, font: int) -> None:
    scale = mm * PX_PER_MM / 22.0
    cv2.putText(im, s, (int(x), int(y)), font, scale, colour, max(1, int(round(scale * 1.6))), cv2.LINE_AA)


def _grid(im, x0, y0, x1, y1, major, minor, minor_on: bool, w_major: float, dotted: bool) -> None:
    s = PX_PER_MM
    if minor_on:
        for k in range(int(round((x1 - x0) / s)) + 1):
            x = int(round(x0 + k * s))
            im[int(y0):int(y1), max(0, x - 1):x + 1] = minor
        for k in range(int(round((y1 - y0) / s)) + 1):
            y = int(round(y0 + k * s))
            im[max(0, y - 1):y + 1, int(x0):int(x1)] = minor
        if dotted:  # minor lines broken into dots, as on some thermal paper
            im[int(y0):int(y1):3, int(x0):int(x1)] = np.maximum(im[int(y0):int(y1):3, int(x0):int(x1)], 246)
    hw = max(1, int(round(w_major * s / 2)))
    for k in range(int(round((x1 - x0) / (5 * s))) + 1):
        x = int(round(x0 + 5 * k * s))
        im[int(y0):int(y1), max(0, x - hw):x + hw] = major
    for k in range(int(round((y1 - y0) / (5 * s))) + 1):
        y = int(round(y0 + 5 * k * s))
        im[max(0, y - hw):y + hw, int(x0):int(x1)] = major


def draw(signal: np.ndarray, fs: float, layout_name: str, rng: np.random.Generator) -> Page:
    """signal: [n, 12] mV, LEADS order, at least the layout's seconds. Every choice comes from rng."""
    lay = LAYOUTS[layout_name]
    style = {}
    thermal = lay.family == "6x1"
    look = "thermal" if thermal else str(rng.choice(["full", "header", "panel"], p=[0.4, 0.35, 0.25]))
    paper = "thermal" if thermal else str(rng.choice(["a4", "letter"]))
    W_mm, H_mm = PAPERS[paper]
    s = PX_PER_MM
    W, H = int(W_mm * s), int(H_mm * s)
    tint = rng.integers(244, 256, 3) if rng.random() < 0.8 else np.array([250, 246, rng.integers(225, 240)])
    im = np.empty((H, W, 3), np.uint8)
    im[:] = tint
    gname = str(rng.choice(["faint", "pink", "red"] if thermal else list(GRIDS)))
    major, minor = (tuple(int(v) for v in c) for c in GRIDS[gname])
    minor_on = bool(rng.random() < 0.6)
    if gname in ("green", "pink") and look == "panel" and rng.random() < 0.5:
        panel_tint = tuple(int(v) for v in (np.array(major) * 0.2 + 255 * 0.8))
    else:
        panel_tint = None
    font = int(rng.choice(_FONTS))
    ink = (0, 0, 0) if rng.random() < 0.8 else (30, 30, 70)

    # the recording's width on paper, and a left margin with room for the calibration pulse
    rec_mm = lay.seconds * lay.mm_per_s                       # 250 mm for every layout here
    pulse_mm = 7.0 if rng.random() < 0.85 else 0.0
    gap_mm = float(rng.choice([0.0, 0.0, 7.0])) if lay.cols == 2 else 0.0  # a second pulse between 6x2 columns
    if rec_mm + pulse_mm + gap_mm > W_mm - 8:
        gap_mm = 0.0
    x0 = rng.uniform(pulse_mm + 2, W_mm - rec_mm - gap_mm - 3)
    n_rows = lay.rows + len(lay.rhythm)
    if look == "full" and lay.rows == 3:
        top, bottom = H_mm * rng.uniform(0.30, 0.42), H_mm - rng.uniform(8, 16)
        gx0, gy0, gx1, gy1 = 0.0, 0.0, W_mm, H_mm
    elif look == "panel":
        m = rng.uniform(8, 16)
        gx0, gy0, gx1, gy1 = max(1.0, x0 - pulse_mm - 3), m, W_mm - 1.5, H_mm - rng.uniform(14, 34)
        top, bottom = gy0 + rng.uniform(1, 8), gy1 - rng.uniform(1, 6)
    else:
        head = rng.uniform(22, 45) if lay.rows < 12 else rng.uniform(12, 24)
        gx0, gy0, gx1, gy1 = 0.0, head, W_mm, H_mm - rng.uniform(0, 10)
        top, bottom = head + rng.uniform(1, 6), gy1 - rng.uniform(3, 8)
    if panel_tint:
        im[int(gy0 * s):int(gy1 * s), int(gx0 * s):int(gx1 * s)] = panel_tint
    _grid(im, gx0 * s, gy0 * s, gx1 * s, gy1 * s, major, minor, minor_on, rng.uniform(0.1, 0.35),
          thermal and rng.random() < 0.5)
    pitch = (bottom - top) / n_rows
    centres = top + pitch * (np.arange(n_rows) + 0.5)
    if lay.rows > 3 and rng.random() < 0.15:                  # some printouts crowd the rows of one column
        centres = centres - pitch * rng.uniform(0, 0.25) * np.linspace(0, 1, n_rows)
    lw = rng.uniform(0.18, 0.5) * s
    col_s, col_mm = lay.seconds / lay.cols, rec_mm / lay.cols
    label_mm = rng.uniform(2.6, 3.8)
    above = rng.random() < 0.6
    sep = rng.random() < 0.6
    n = signal.shape[0]
    flip = {"-": -1.0}

    def trace(name: str, t0: float, t1: float, xs_mm: float, yc: float) -> None:
        sign = flip.get(name[0], 1.0)
        j = LEADS.index(name.lstrip("-"))
        a, b = int(round(t0 * fs)), min(n, int(round(t1 * fs)))
        v = np.nan_to_num(signal[a:b, j]) * sign
        xs = xs_mm + np.arange(b - a) / fs * lay.mm_per_s
        _line(im, np.stack([xs * s, (yc - 10.0 * v) * s], 1), ink, lw)

    def pulse(x: float, yc: float) -> None:
        p = np.array([(0, 0), (1, 0), (1, -10), (6, -10), (6, 0), (7, 0)], float)
        _line(im, (p + [x, yc]) * s, ink, lw)

    for r, row in enumerate(lay.block):
        yc = centres[r]
        if pulse_mm:
            pulse(x0 - pulse_mm, yc)
        for c, name in enumerate(row):
            xs = x0 + c * col_mm + c * gap_mm
            if c and gap_mm:
                pulse(xs - gap_mm, yc)
            trace(name, c * col_s, (c + 1) * col_s, xs, yc)
            if c and sep and not gap_mm:
                _line(im, [((xs) * s, (yc - 4) * s), (xs * s, (yc + 4) * s)], ink, lw)
            dy = -min(6.0, pitch * 0.33) if above else min(7.0, pitch * 0.4)
            _text(im, name, (xs + 1) * s, (yc + dy) * s, label_mm, ink, font)
    for k, name in enumerate(lay.rhythm):
        yc = centres[lay.rows + k]
        if pulse_mm:
            pulse(x0 - pulse_mm, yc)
        trace(name, 0.0, lay.seconds, x0, yc)
        _text(im, name, (x0 + 1) * s, (yc + (-5 if above else 6)) * s, label_mm, ink, font)
    _furniture(im, rng, look, gy0 if look == "header" or thermal else top - 8, W_mm, H_mm, lay, font)

    ya, yb = centres[0] - pitch / 2, centres[lay.rows - 1] + pitch / 2
    x1 = x0 + rec_mm + gap_mm * (lay.cols - 1)
    block = np.array([(x0, ya), (x1, ya), (x1, yb), (x0, yb)], float) * s
    style.update(look=look, paper=paper, grid=gname, minor=minor_on, rows=n_rows)
    return Page(im, layout_name, lay, block, style)


def _furniture(im, rng, look, text_bottom_mm, W_mm, H_mm, lay, font) -> None:
    """Header text, a QR-like block, the speed line: what real pages carry around the traces."""
    s = PX_PER_MM
    size = rng.uniform(2.2, 3.4)
    for x in (6, W_mm * 0.36, W_mm * 0.66):
        y = 6.0
        while y < min(text_bottom_mm - 1, 45) and rng.random() < 0.85:
            word = str(rng.choice(_WORDS))
            _text(im, f"{word}: {rng.integers(1, 999)}" if rng.random() < 0.5 else word, x * s, y * s, size,
                  (0, 0, 0), font)
            y += size * 1.9
    if rng.random() < 0.35:
        q, cell = int(rng.integers(17, 26)), int(0.6 * s)
        code = (rng.random((q, q)) < 0.5).astype(np.uint8) * 255
        code = cv2.resize(code, (q * cell, q * cell), interpolation=cv2.INTER_NEAREST)
        x, y = im.shape[1] - q * cell - int(4 * s), int(3 * s)
        if rng.random() < 0.3:
            x, y = int(4 * s), im.shape[0] - q * cell - int(3 * s)
        im[y - 8:y + q * cell + 8, x - 8:x + q * cell + 8] = 255
        im[y:y + q * cell, x:x + q * cell] = code[..., None]
    if rng.random() < 0.7:
        _text(im, f"{lay.mm_per_s:.0f} mm/s   10 mm/mV   0.05-150 Hz", rng.uniform(20, 120) * s, (H_mm - 3) * s, 2.6,
              (0, 0, 0), font)
    if rng.random() < 0.2:  # blacked-out names, as on shared real printouts
        for _ in range(int(rng.integers(1, 5))):
            x, y = rng.uniform(5, W_mm * 0.6) * s, rng.uniform(4, 22) * s
            cv2.rectangle(im, (int(x), int(y)), (int(x + rng.uniform(10, 40) * s), int(y + 4 * s)), (0, 0, 0), -1)
