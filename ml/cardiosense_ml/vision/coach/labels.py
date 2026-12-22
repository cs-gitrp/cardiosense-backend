"""What the pinned digitiser really gets on an image: the training target and the truth of every evaluation.

Definition (used for synthetic and real images alike):
- the served digitiser (`open_ecg_runner.run`: Open-ECG-Digitizer 345f44e, resample 3000, the served layout file)
  with the page's true layout family as its hint, as when the person (or the coach) has told it the layout. The
  benchmark's numbers are conditioned the same way (its configuration holds only the 3x4 layouts);
- its canonical lines stretched over the page's known duration (`digitisers.from_open_ecg`), scored per lead with the
  Challenge 2024 SNR on the printed samples only (`metrics.challenge_lead`, crop=True: the same correlation on the
  printed columns only, several times faster, checked against the official computation in the probe job);
- nothing recovered for a lead = 0 dB, as the Challenge scores it; a page the tool fails on = 0 dB for every lead.

Digitising (GPU) and scoring (CPU) are separate steps: `digitise` returns the signal, `score` the numbers.
"""
from __future__ import annotations

import time

import numpy as np

from ...io.ecg import LEADS
from .. import digitisers as dg
from .. import metrics as mt


def digitise(rgb: np.ndarray, tool_dir: str, device: str, family: str, n: int,
             leads: tuple[str, ...]) -> tuple[np.ndarray | None, dict]:
    """(signal [n, 12] mV or None, details). Needs torch and the tool; never raises for a page it cannot read."""
    from .. import open_ecg_runner as runner

    t0 = time.time()
    try:
        out = runner.run(rgb, tool_dir, device, 3000, family)
    except Exception as e:  # the tool's own failure on this page is a result: 0 dB
        return None, {"error": f"{type(e).__name__}: {e}"[:200], "seconds": round(time.time() - t0, 2)}
    est = dg.from_open_ecg(out["canonical_uv"].T if out["canonical_uv"].size else None, n, leads)
    info = {"layout": out["layout_name"], "cost": round(float(out["layout_cost"]), 4), "labels_found": out["n_detected"],
            "rows": int(out["rows_px"].shape[0]), "px_per_mm": round(out["px_per_mm"], 3), "rotated": out["rotated"],
            "seconds": round(time.time() - t0, 2), "times": out["times"]}
    return est, info


def score(true: np.ndarray, est: np.ndarray | None, mask: np.ndarray, fs: float, crop: bool = True) -> dict:
    """Per-lead Challenge SNR (dB, None for a lead that is not printed), recovered share, and the page mean."""
    snr, rec = [], []
    for j in range(len(LEADS)):
        m = mask[:, j]
        if not m.any():
            snr.append(None)
            rec.append(None)
            continue
        ref = np.where(m, true[:, j], np.nan)
        e = np.full(true.shape[0], np.nan) if est is None else np.where(m, est[:, j], np.nan)
        s = mt.challenge_lead(ref, e, fs, crop=crop)["snr"] if np.isfinite(e).any() else 0.0
        # NaN only when the reference is exactly flat (a lead that was off): no accuracy to speak of, not scored
        snr.append(float(s) if np.isfinite(s) else None)
        rec.append(float(np.isfinite(e[m]).mean()))
    have = [s for s in snr if s is not None]
    return {"snr": snr, "recovered": rec, "page_snr": float(np.mean(have)) if have else None}
