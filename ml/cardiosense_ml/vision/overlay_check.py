"""Does the overlay lie on the printed trace? Measured in millimetres of paper, on the uploaded image itself.

The site draws a line over the person's photograph for every lead it read, so they can check any lead by eye. That
drawing is only worth looking at if it sits on the ink. The plan's bar (A6.1, written 14 Dec 2026) is
**"Overlay aligned within 1 mm on the D0 test images"**, and until now nothing measured it.

HOW
  For each point of each drawn polyline, walk up and down the page from that point - along the direction that is
  vertical on the *printed page*, not in the photograph, so a rotated or keystoned picture is handled - and find the
  nearest ink. The distance is reported in millimetres of paper, using the digitiser's own `px_per_mm` carried through
  the same geometry the overlay was drawn with.

WHAT IT CANNOT SEE
  - It is one-sided. A line drawn on the *wrong lead's* trace also lands on ink and reads as 0 mm. Whether the right
    lead was read is a different measurement, and the digitisation benchmark already makes it: per-lead SNR against
    the machine's own signal. Alignment says where the line is drawn; SNR says whether it is the right line. Neither
    is enough alone.
  - Ink is thick. A trace drawn with a 0.3 mm pen on a 0.1 mm grid cannot be located to better than about a fifth of
    a millimetre, so a perfect overlay reads a little above 0 and this measure cannot tell 0.0 mm from 0.2 mm.
  - It needs ink to find. Where the paper is blown out, folded or shadowed there is nothing to compare against;
    those points are counted and reported as "no ink found", never as a distance of 0.

INK
  Ink is dark in every channel. An ECG grid is usually red or orange - bright in red, dark in green and blue - so a
  mask built from the *brightest* channel keeps the trace and drops the grid, which a grey-level threshold would not.
"""
from __future__ import annotations

import numpy as np

INK_FRACTION = 0.6        # ink is at most this share of the paper's own brightness
WINDOW_MM = 3.0           # how far up and down the page a point looks for ink (a row of leads is ~8 mm tall)
STEP_MM = 0.05            # how finely that walk is sampled
LATTICE = 7               # scale is measured on a LATTICE x LATTICE grid of the traced area, not assumed uniform


def ink_mask(rgb: np.ndarray, fraction: float = INK_FRACTION) -> np.ndarray:
    """True where the page is inked. rgb: [h, w, 3] uint8. The paper's brightness is its own median, so an
    underexposed photograph is not read as one big blot."""
    bright = np.asarray(rgb, dtype=np.float32)
    bright = bright.max(axis=2) if bright.ndim == 3 else bright
    paper = float(np.median(bright))
    if not np.isfinite(paper) or paper <= 0:
        return np.zeros(bright.shape, bool)
    return bright <= fraction * paper


def _up_direction(out: dict, page_w: int, page_h: int, xs_al: np.ndarray, ys_al: np.ndarray):
    """At each aligned point, where 1 mm down the printed page lands in the uploaded image: (x, y, dx, dy, px_per_mm).
    Built from the same Geometry the overlay was drawn with, so the two cannot drift apart."""
    from cardiosense_ml.vision.photo import Geometry

    geo = Geometry(out, page_w, page_h)
    ppm_al = float(out.get("px_per_mm") or 0)
    if ppm_al <= 0:
        raise ValueError("the digitiser did not report px_per_mm: millimetres are not defined for this page")
    gx, gy = np.meshgrid(xs_al, ys_al)
    x0, y0 = geo(gx.ravel(), gy.ravel())
    x1, y1 = geo(gx.ravel(), gy.ravel() + ppm_al)   # one millimetre down the printed page
    dx, dy = x1 - x0, y1 - y0
    px_per_mm = np.hypot(dx, dy)
    ok = px_per_mm > 1e-6
    return x0[ok], y0[ok], (dx / np.where(ok, px_per_mm, 1))[ok], (dy / np.where(ok, px_per_mm, 1))[ok], px_per_mm[ok]


def _rows_span(out: dict) -> tuple[float, float]:
    rows = np.asarray(out.get("rows_px"), float)
    if rows.ndim != 2 or not rows.size or not np.isfinite(rows).any():
        raise ValueError("no traced rows: there is no overlay to measure")
    med = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in rows])
    med = med[np.isfinite(med)]
    pitch = float(np.median(np.diff(np.sort(med)))) if med.size > 1 else 60.0
    return float(med.min() - pitch), float(med.max() + pitch)


def alignment(rgb: np.ndarray, leads: dict, out: dict, page_w: int, page_h: int,
              window_mm: float = WINDOW_MM, step_mm: float = STEP_MM) -> dict:
    """How far every drawn point sits from the nearest ink, in millimetres of paper.

    rgb: the uploaded image as [h, w, 3]. leads: the response's image["leads"] block, whose polylines are in that
    image's own pixels. Returns per-lead and whole-page figures; `distances_mm` is every point that found ink.
    """
    mask = ink_mask(rgb)
    h, w = mask.shape
    y_lo, y_hi = _rows_span(out)
    xs_al = np.linspace(float(out["first"]), float(out["last"]), LATTICE)
    ys_al = np.linspace(y_lo, y_hi, LATTICE)
    lx, ly, ldx, ldy, lppm = _up_direction(out, page_w, page_h, xs_al, ys_al)
    if not lx.size:
        raise ValueError("the page's geometry collapses to a point: millimetres cannot be placed on this image")
    steps = np.arange(0.0, window_mm + step_mm / 2, step_mm)
    walk = np.concatenate([[0.0], np.repeat(steps[1:], 2) * np.tile([1.0, -1.0], steps.size - 1)])  # 0, +s, -s, ...

    per_lead, every, no_ink_total, points_total = {}, [], 0, 0
    for lead, v in (leads or {}).items():
        d_lead: list[float] = []
        no_ink = 0
        for poly in v.get("traces") or []:
            pts = np.asarray(poly, float)
            if pts.ndim != 2 or not pts.size:
                continue
            px, py = pts[:, 0], pts[:, 1]
            near = np.argmin((lx[None, :] - px[:, None]) ** 2 + (ly[None, :] - py[:, None]) ** 2, axis=1)
            dx, dy, ppm = ldx[near], ldy[near], lppm[near]
            # [points, steps]: walk out from each drawn point along the page's own vertical
            sx = np.rint(px[:, None] + dx[:, None] * ppm[:, None] * walk[None, :]).astype(np.int64)
            sy = np.rint(py[:, None] + dy[:, None] * ppm[:, None] * walk[None, :]).astype(np.int64)
            inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
            hit = np.zeros(sx.shape, bool)
            hit[inside] = mask[sy[inside], sx[inside]]
            found = hit.any(axis=1)
            first = np.argmax(hit, axis=1)
            d = np.abs(walk[first])
            d_lead += d[found].tolist()
            no_ink += int((~found).sum())
        points_total += len(d_lead) + no_ink
        no_ink_total += no_ink
        if d_lead or no_ink:
            a = np.asarray(d_lead)
            per_lead[lead] = {
                "points": len(d_lead) + no_ink,
                "no_ink_found": no_ink,
                "median_mm": round(float(np.median(a)), 3) if a.size else None,
                "p95_mm": round(float(np.percentile(a, 95)), 3) if a.size else None,
                "worst_mm": round(float(a.max()), 3) if a.size else None,
                "within_1mm": round(float((a <= 1.0).mean()), 4) if a.size else None,
            }
            every += d_lead
    a = np.asarray(every)
    return {
        "leads": per_lead,
        "points": points_total,
        "no_ink_found": no_ink_total,
        "no_ink_share": round(no_ink_total / points_total, 4) if points_total else None,
        "median_mm": round(float(np.median(a)), 3) if a.size else None,
        "p95_mm": round(float(np.percentile(a, 95)), 3) if a.size else None,
        "worst_mm": round(float(a.max()), 3) if a.size else None,
        "within_1mm": round(float((a <= 1.0).mean()), 4) if a.size else None,
        "window_mm": window_mm,
        "px_per_mm_uploaded": {"median": round(float(np.median(lppm)), 3),
                               "min": round(float(lppm.min()), 3), "max": round(float(lppm.max()), 3)},
        "distances_mm": [round(float(x), 3) for x in a],
    }
