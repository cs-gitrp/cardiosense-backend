"""Draw a 12-lead ECG as a paper printout (3x4 + lead II rhythm strip, 25 mm/s, 10 mm/mV, red grid), with a
printed header and machine statements. For tests and demos: a printout whose true signal and text we know, made
from our own demo ECGs (PTB-XL, CC BY 4.0), so no third-party image needs to be shipped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io.ecg import LEADS

ROWS = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"))


def _font(size: int):
    from PIL import ImageFont

    for cand in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            pass
    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default(size=size)


def render_printout(signal: np.ndarray, fs: float, header: list[str] | None = None,
                    statements: list[str] | None = None, px_per_mm: float = 8.0, seconds: float = 10.0,
                    margin_mm: float = 10.0):
    """signal: [n, 12] mV in LEADS order. Returns a PIL RGB image (A4-landscape-like, 297 x 210 mm)."""
    from PIL import Image, ImageDraw

    W_mm, H_mm = 297.0, 210.0
    W, H = int(W_mm * px_per_mm), int(H_mm * px_per_mm)
    im = Image.new("RGB", (W, H), (255, 252, 250))
    d = ImageDraw.Draw(im)
    grid_top_mm = 45.0
    for k in range(int(W_mm) + 1):
        x = k * px_per_mm
        d.line([(x, grid_top_mm * px_per_mm), (x, H)], fill=(250, 200, 200) if k % 5 else (235, 120, 120),
               width=1 if k % 5 else 2)
    for k in range(int(H_mm - grid_top_mm) + 1):
        y = (grid_top_mm + k) * px_per_mm
        d.line([(0, y), (W, y)], fill=(250, 200, 200) if k % 5 else (235, 120, 120), width=1 if k % 5 else 2)
    f_head, f_lab = _font(int(3.2 * px_per_mm)), _font(int(3.0 * px_per_mm))
    y = 4 * px_per_mm
    for line in header or []:
        d.text((margin_mm * px_per_mm, y), line, fill=(0, 0, 0), font=f_head)
        y += 4.6 * px_per_mm
    y_st = 4 * px_per_mm
    for line in statements or []:
        d.text((150 * px_per_mm, y_st), line, fill=(0, 0, 0), font=f_head)
        y_st += 4.6 * px_per_mm
    col_s = seconds / 4
    x0 = margin_mm + 10  # room for the calibration pulse
    width_mm = seconds * 25.0
    row_mm = [grid_top_mm + 25 + 35 * r for r in range(4)]
    n = signal.shape[0]

    def trace(lead: str, t0: float, t1: float, base_mm: float, x_start_mm: float):
        j = LEADS.index(lead)
        a, b = int(round(t0 * fs)), min(n, int(round(t1 * fs)))
        v = signal[a:b, j]
        xs = (x_start_mm + np.arange(b - a) / fs * 25.0) * px_per_mm
        ys = (base_mm - np.nan_to_num(v) * 10.0) * px_per_mm
        d.line(list(zip(xs.tolist(), ys.tolist())), fill=(0, 0, 0), width=max(1, int(px_per_mm / 4)))

    for r, row in enumerate(ROWS):
        base = row_mm[r]
        _pulse(d, margin_mm, base, px_per_mm)
        for c, lead in enumerate(row):
            trace(lead, c * col_s, (c + 1) * col_s, base, x0 + c * col_s * 25.0)
            d.text(((x0 + c * col_s * 25.0 + 1) * px_per_mm, (base + 4) * px_per_mm), lead, fill=(0, 0, 0), font=f_lab)
    _pulse(d, margin_mm, row_mm[3], px_per_mm)
    trace("II", 0, seconds, row_mm[3], x0)
    d.text(((x0 + 1) * px_per_mm, (row_mm[3] + 4) * px_per_mm), "II", fill=(0, 0, 0), font=f_lab)
    d.text((40 * px_per_mm, (H_mm - 6) * px_per_mm), "25mm/s    10mm/mV    0.05-150 Hz", fill=(0, 0, 0), font=f_lab)
    assert x0 + width_mm < W_mm
    return im


def _pulse(d, x_mm: float, base_mm: float, ppm: float) -> None:
    pts = [(x_mm, base_mm), (x_mm + 1, base_mm), (x_mm + 1, base_mm - 10), (x_mm + 6, base_mm - 10),
           (x_mm + 6, base_mm), (x_mm + 8, base_mm)]
    d.line([(a * ppm, b * ppm) for a, b in pts], fill=(0, 0, 0), width=max(1, int(ppm / 4)))
