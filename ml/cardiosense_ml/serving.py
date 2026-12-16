"""Model inputs as the served product builds them, one function per kind of member.

The same functions build the inputs when a bundle's numbers are measured (kaggle/job_build_bundles.py) and when the
API reads an upload (diagnose.Diagnoser), so the cut-offs, calibration and conformal fits in a bundle describe
exactly what a user gets.

  scratch     100 Hz millivolts for the models trained from scratch, first max_seconds, as they were trained
              (io.ecg.model_window). NaN (not recorded) stays NaN.
  scratch_hp  the same with a 0.5 Hz high-pass. NOT served: it removes baseline wander's harm, but on the 71
              statements it costs 0.003 macro AUC on clean records, concentrated in ST/T statements (ST depression
              -0.031, low T -0.028, long QT -0.027): a 0.5 Hz high-pass distorts the ST segment, which is why
              diagnostic ECG standards use 0.05 Hz. The fix for wander is training with wander (FINDINGS, 14 Dec).
  ecgfounder  exactly 10 s at 500 Hz, ECGFounder's own preprocessing (notch, 0.67-40 Hz band-pass, median baseline
              removal, z-score), all 12 leads required.
"""
from __future__ import annotations

import numpy as np

from .io.ecg import ECG, ECGInputError, model_window, resample

HIGHPASS_HZ = 0.5
FOUNDER_FS, FOUNDER_SECONDS = 500, 10.0


def highpass(x: np.ndarray, fs: float, cutoff: float = HIGHPASS_HZ) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth high-pass over time ([time, leads]); each recorded stretch on its own."""
    from scipy.signal import butter, filtfilt

    b, a = butter(2, cutoff, btype="high", fs=fs)
    out = np.full(x.shape, np.nan, np.float32)
    pad = 3 * max(len(a), len(b))
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if not ok.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s > pad:
                out[s:e, j] = filtfilt(b, a, x[s:e, j].astype(np.float64))
    return out


def scratch(ecg: ECG, fs: float = 100.0, max_seconds: float = 10.0, allow_missing: bool = False):
    return model_window(ecg, fs=fs, max_seconds=max_seconds, allow_missing=allow_missing)


def scratch_hp(ecg: ECG, fs: float = 100.0, max_seconds: float = 10.0, allow_missing: bool = False):
    x, notes = model_window(ecg, fs=fs, max_seconds=max_seconds, allow_missing=allow_missing)
    return highpass(x, fs), notes


def ecgfounder(ecg: ECG, fs: float = FOUNDER_FS, max_seconds: float = FOUNDER_SECONDS, allow_missing: bool = False):
    from .data.prepare import ecgfounder_preprocess

    if allow_missing:
        raise ValueError("ECGFounder needs all 12 leads")
    if ecg.missing or not np.isfinite(ecg.signal).all():
        raise ECGInputError("This model needs all 12 leads recorded throughout.")
    if ecg.seconds < FOUNDER_SECONDS - 1e-6:
        raise ECGInputError(f"This model reads exactly {FOUNDER_SECONDS:g} s; the recording is {ecg.seconds:.1f} s.")
    x = resample(ecg, fs)[: int(round(FOUNDER_SECONDS * fs))]
    notes = [f"The first {FOUNDER_SECONDS:g} s of {ecg.seconds:.0f} s were analysed."] if ecg.seconds > FOUNDER_SECONDS + 1e-6 else []
    return ecgfounder_preprocess(x, int(fs)).astype(np.float32), notes


def wander_score(sig: np.ndarray, fs: float) -> float:
    """Baseline wander in mV: the largest peak-to-peak of the slow (< 0.5 Hz) part of any recorded lead.
    Used to route a reading to the wander-trained models (wander_eval.run_routing)."""
    from scipy.signal import butter, filtfilt

    b, a = butter(2, 0.5, btype="low", fs=fs)
    best = 0.0
    for j in range(sig.shape[1]):
        x = np.asarray(sig[:, j], float)
        if np.isfinite(x).all() and len(x) > 3 * max(len(a), len(b)):
            best = max(best, float(np.ptp(filtfilt(b, a, x - np.median(x)))))
    return best


WANDER_FS, WANDER_SECONDS = 500.0, 10.0


def wander_mV(ecg: ECG, max_seconds: float = WANDER_SECONDS) -> float:
    """The wander score that routes a reading (wander_bundles.py): wander_score of the part the models read (the
    first max_seconds) at 500 Hz, exactly as it was measured when the threshold was chosen (10 s PTB-XL at 500 Hz)."""
    from dataclasses import replace

    part = replace(ecg, signal=ecg.signal[: int(round(max_seconds * ecg.fs))])
    sig = part.signal if ecg.fs == WANDER_FS else resample(part, WANDER_FS)
    return wander_score(sig, WANDER_FS)


def needs(prep: str) -> dict:
    """What a member needs before it can run: minimum seconds, whether partial leads are allowed."""
    return {"scratch": {"min_seconds": 2.5}, "scratch_hp": {"min_seconds": 2.5},
            "ecgfounder": {"min_seconds": FOUNDER_SECONDS}}[prep]


PREPROCESS = {"scratch": scratch, "scratch_hp": scratch_hp, "ecgfounder": ecgfounder}
