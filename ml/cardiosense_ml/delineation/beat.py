"""The median beat the delineation model reads: built exactly like measure.measure() builds its own, but wider.

Same band-pass (0.5-40 Hz), same R-peak detector and lead order (II, then V5, then I), same median over beats; only
the window is wider (0.50 s before R to 0.78 s after) so that long PR intervals and long QT intervals still fit.
The training data (kaggle/job_delin_data.py) and the product (measure_learned.py) both call prepare(), so the model
sees in use exactly what it saw in training.
"""
from __future__ import annotations

import numpy as np

from ..measure import LEADS, _bandpass, _r_peaks, median_beat

FS = 500
PRE_S, POST_S = 0.50, 0.78
PRE, POST = int(PRE_S * FS), int(POST_S * FS)  # 250 + 390 samples
LENGTH = PRE + POST  # 640 = 5 x 2^7, divisible by the U-Net's 16x down-sampling


def to_fs(sig: np.ndarray, fs: float, target: int = FS) -> np.ndarray:
    """Resample [time, leads] to `target` Hz (polyphase; NaN leads stay NaN)."""
    if int(round(fs)) == target:
        return np.asarray(sig, float)
    from fractions import Fraction

    from scipy.signal import resample_poly

    fr = Fraction(target, int(round(fs))).limit_denominator(1000)
    sig = np.asarray(sig, float)
    out = resample_poly(np.nan_to_num(sig), fr.numerator, fr.denominator, axis=0)
    missing = ~np.isfinite(sig).any(axis=0)
    out[:, missing] = np.nan
    return out


def r_peaks(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """R peaks exactly as measure.measure() finds them: lead II, else V5, else I (needs at least 3 beats)."""
    r = np.array([], int)
    for name in ("II", "V5", "I"):
        try:
            r = _r_peaks(x[:, LEADS.index(name)], fs)
        except Exception:
            r = np.array([], int)
        if len(r) >= 3:
            break
    return r


def prepare(sig: np.ndarray, fs: float = FS) -> dict:
    """sig: [time, 12] mV, standard lead order (NaN for a lead not recorded), any sampling rate >= 250 Hz.

    Returns {"ok", "beat" [LENGTH, 12] mV (R at index PRE), "x" (filtered signal at 500 Hz), "r", "rr_s",
    "n_beats", "recorded"} or {"ok": False, "reason"}.
    """
    sig = to_fs(sig, fs)
    recorded = [LEADS[j] for j in range(12) if np.isfinite(sig[:, j]).any()]
    x = _bandpass(np.nan_to_num(sig), FS)
    r = r_peaks(x)
    if len(r) < 3:
        return {"ok": False, "reason": "no reliable heartbeats found"}
    keep = r[(r - PRE >= 0) & (r + POST <= len(x))]
    if len(keep) < 1:
        return {"ok": False, "reason": "recording too short for a median beat"}
    beat, r0 = median_beat(x, keep, FS, PRE_S, POST_S)
    assert r0 == PRE and beat.shape == (LENGTH, 12)
    for j, name in enumerate(LEADS):  # a lead that was never recorded stays exactly zero
        if name not in recorded:
            beat[:, j] = 0.0
    return {"ok": True, "beat": beat.astype(np.float32), "x": x, "r": r, "rr_s": float(np.median(np.diff(r))) / FS,
            "n_beats": int(len(keep)), "recorded": recorded}


def normalise(beat: np.ndarray) -> np.ndarray:
    """[LENGTH, 12] mV -> [12, LENGTH] model input: per-lead median removed, one scale for all leads.

    One scale (the largest absolute value in the beat) keeps the relative size of the leads and of P, QRS and T,
    which a per-lead scale would destroy (a 0.1 mV T wave must stay small next to a 2 mV R wave).
    """
    b = np.asarray(beat, np.float32)
    b = b - np.median(b, axis=0, keepdims=True)
    s = float(np.abs(b).max())
    return (b / max(s, 1e-3)).T.astype(np.float32).copy()
