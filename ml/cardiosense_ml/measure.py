"""Classical ECG measurements and a signal-quality gate (signal processing, no deep learning).

measure():  heart rate, PR, QRS, QT, QTc (Bazett, Fridericia) and frontal QRS axis.
  R peaks and wave boundaries come from NeuroKit2 (cleaning + DWT delineation) on leads II, V5 and I; per-beat
  intervals are taken as medians over beats, then over leads. The axis uses the net QRS area in leads I and aVF.
quality():  per-lead checks (flat, clipped, very noisy, baseline wander, implausible amplitude) and an overall
  verdict, so the product can say "can't read this ECG" instead of guessing.
Validated against GE 12SL measurements from PTB-XL+ (see kaggle/job_measure_ptbxlplus.py).
"""
from __future__ import annotations

import numpy as np

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _bandpass(sig: np.ndarray, fs: int, lo: float = 0.5, hi: float = 40.0) -> np.ndarray:
    from scipy.signal import butter, filtfilt

    b, a = butter(2, [lo, hi], btype="bandpass", fs=fs)
    return filtfilt(b, a, sig, axis=0)


def _r_peaks(lead: np.ndarray, fs: int) -> np.ndarray:
    import neurokit2 as nk

    _, info = nk.ecg_peaks(nk.ecg_clean(lead, sampling_rate=fs), sampling_rate=fs)
    return np.asarray(info["ECG_R_Peaks"], int)


def _p_onset_offset(lead: np.ndarray, r: np.ndarray, fs: int) -> float:
    """Median P onset relative to R (samples, negative), from NeuroKit's DWT delineation."""
    import neurokit2 as nk

    _, waves = nk.ecg_delineate(nk.ecg_clean(lead, sampling_rate=fs), r, sampling_rate=fs, method="dwt")
    p = np.asarray(waves["ECG_P_Onsets"], float)
    d = p - r[: len(p)]
    d = d[np.isfinite(d) & (d < -0.04 * fs) & (d > -0.40 * fs)]
    return float(np.median(d)) if len(d) >= 2 else np.nan


def median_beat(sig: np.ndarray, r: np.ndarray, fs: int, pre: float = 0.35, post: float = 0.60):
    a, b = int(pre * fs), int(post * fs)
    keep = r[(r - a >= 0) & (r + b <= len(sig))]
    beats = np.stack([sig[k - a : k + b] for k in keep])  # [beats, time, leads]
    return np.median(beats, axis=0), a


# Tuned on 600 PTB-XL fold 1-8 records against GE 12SL and reported once on fold 10
# (results/measurements_vs_12sl.json, "chosen_params"); tests/test_measure.py keeps the two in sync.
DEFAULT_PARAMS = {"qrs_thr": 0.06, "t_method": "threshold", "t_frac": 0.05}


def measure(sig: np.ndarray, fs: int = 500, params: dict | None = None) -> dict:
    """sig: [time, 12] in mV, standard lead order. Global (12-lead) intervals, like ECG machines report.

    params (tuned on PTB-XL training folds against GE 12SL, see kaggle/job_measure_ptbxlplus.py):
      qrs_thr  fraction of the spatial-velocity peak that marks QRS onset/offset
      t_method "tangent" (steepest-descent tangent meets baseline) or "threshold" (|T| falls below t_frac of its peak)
    """
    prm = {**DEFAULT_PARAMS, **(params or {})}
    x = _bandpass(np.nan_to_num(np.asarray(sig, float)), fs)
    r = np.array([], int)
    for name in ("II", "V5", "I"):
        try:
            r = _r_peaks(x[:, LEADS.index(name)], fs)
        except Exception:
            r = np.array([], int)
        if len(r) >= 3:
            break
    if len(r) < 3:
        return {"ok": False, "reason": "no reliable heartbeats found"}
    rr = float(np.median(np.diff(r))) / fs
    beat, r0 = median_beat(x, r, fs)
    # spatial velocity: how fast all 12 leads change together
    v = np.abs(np.diff(beat, axis=0)).sum(axis=1)
    v = np.convolve(v, np.ones(max(1, int(0.008 * fs))) / max(1, int(0.008 * fs)), mode="same")
    base = np.median(v[: int(0.10 * fs)])
    win = slice(r0 - int(0.12 * fs), r0 + int(0.16 * fs))
    peak = v[win].max()
    thr = base + prm["qrs_thr"] * (peak - base)
    # scan in from the window edges: the first and last points above threshold bound the QRS
    # (scanning out from R would stop at the R apex, where the slope is briefly zero)
    lo, hi = r0 - int(0.12 * fs), r0 + int(0.16 * fs)
    above = np.where(v[lo:hi] > thr)[0]
    if not len(above):
        return {"ok": False, "reason": "QRS boundaries not found"}
    on, off = lo + int(above[0]), lo + int(above[-1]) + 1
    # T end: tangent at the steepest descent after the T peak, in the lead with the largest T wave
    t_lo, t_hi = off + int(0.08 * fs), min(len(beat) - 2, r0 + int(min(0.55, 0.7 * rr) * fs))
    t_end = np.nan
    if t_hi > t_lo + 10:
        seg = beat[t_lo:t_hi] - beat[on]
        lead = int(np.argmax(np.abs(seg).max(axis=0)))
        y = seg[:, lead] * np.sign(seg[np.argmax(np.abs(seg[:, lead])), lead])
        pk = int(np.argmax(y))
        dy = np.diff(y)
        if prm["t_method"] == "threshold":
            below = np.where(y[pk:] < prm["t_frac"] * y[pk])[0]
            if len(below):
                t_end = t_lo + pk + below[0]
        elif pk < len(dy) - 2:
            k = pk + int(np.argmin(dy[pk:]))
            if dy[k] < 0:
                t_end = t_lo + k + y[k] / -dy[k]
    recorded = {LEADS[j] for j in range(12) if np.isfinite(np.asarray(sig[:, j], float)).any()}
    p_on = np.nan
    for name in ("II", "I"):
        if name in recorded:
            try:
                p_on = _p_onset_offset(x[:, LEADS.index(name)], r, fs)
            except Exception:
                p_on = np.nan
            if np.isfinite(p_on):
                break
    ms = lambda samples: float(samples) / fs * 1000
    qt = ms(t_end - on) if np.isfinite(t_end) else np.nan
    pr = ms((on - r0) - p_on) if np.isfinite(p_on) else np.nan
    area = lambda name: float((beat[on:off, LEADS.index(name)] - beat[on, LEADS.index(name)]).sum())
    out = {
        "ok": True, "heart_rate_bpm": 60.0 / rr, "rr_ms": rr * 1000, "pr_ms": pr if 60 <= pr <= 400 else np.nan,
        "qrs_ms": ms(off - on), "qt_ms": qt, "qtc_bazett_ms": qt / np.sqrt(rr), "qtc_fridericia_ms": qt / np.cbrt(rr),
        # the frontal axis needs both I and aVF actually recorded (or derived from I and II)
        "qrs_axis_deg": float(np.degrees(np.arctan2(area("aVF"), area("I")))) if {"I", "aVF"} <= recorded else None,
        "beats": int(len(r)), "leads_used": sorted(recorded, key=LEADS.index),
    }
    out["check"] = plausibility(out)
    return out


# Outside these ranges a value is far more likely a measurement failure than a finding; the product shows it marked
# "check", never as a plain number. (Wide-QRS conduction blocks reach about 200 ms; the 12SL comparison showed our
# failures cluster at 50-100 ms too wide, and below 60 ms.)
PLAUSIBLE = {"heart_rate_bpm": (25, 250), "pr_ms": (70, 350), "qrs_ms": (60, 200), "qtc_bazett_ms": (300, 650),
             "qtc_fridericia_ms": (300, 650)}


def plausibility(m: dict) -> list[str]:
    flags = []
    for key, (lo, hi) in PLAUSIBLE.items():
        v = m.get(key)
        if v is not None and np.isfinite(v) and not (lo <= v <= hi):
            flags.append(key)
    return flags


def _lead_issues(x: np.ndarray, fs: int, hi, lo) -> list[str]:
    """Problems in one fully recorded stretch of a lead (thresholds validated on PTB-XL, see quality_eval.py)."""
    from scipy.signal import filtfilt

    issues = []
    span = np.ptp(x)
    if np.std(x) < 0.01 or span < 0.05:
        issues.append("flat line (lead off?)")
    else:
        at_edge = np.mean((x >= x.max() - 1e-3 * span) | (x <= x.min() + 1e-3 * span))
        if at_edge > 0.05:
            issues.append("clipped")
        if span > 10:
            issues.append("implausible amplitude")
        if hi is not None:  # None below 100 Hz sampling: no band above 40 Hz to look at
            noise = np.std(filtfilt(*hi, x)) / (np.std(x) + 1e-9)
            if noise > 0.5:
                issues.append("very noisy")
        wander = np.ptp(filtfilt(*lo, x))
        if wander > 1.5:
            issues.append("baseline wander")
    return issues


MIN_STRETCH_SECONDS = 2.0  # a partly recorded lead must be one recorded stretch at least this long (a printout: 2.5 s)


def quality(sig: np.ndarray, fs: int = 500) -> dict:
    """Return per-lead problems and an overall verdict ('good', 'usable', 'unreadable').

    A lead recorded only in part (a digitised 3x4 printout shows each lead for 2.5 s) is judged on its recorded
    stretch when it is one stretch of at least MIN_STRETCH_SECONDS; anything else (fragments, holes, too little) is
    "missing samples". Fully recorded leads are judged exactly as before. Below 100 Hz sampling there is no band
    above 40 Hz, so the noise check is skipped ("noise_check": "none").
    """
    from scipy.signal import butter

    problems: dict[str, list[str]] = {}
    not_recorded: list[str] = []
    partly: list[str] = []
    hi = butter(2, 40, btype="high", fs=fs) if fs >= 100 else None
    lo = butter(2, 0.5, btype="low", fs=fs)
    for j, name in enumerate(LEADS):
        x = np.asarray(sig[:, j], float)
        finite = np.isfinite(x)
        if not finite.any():  # a lead that was never recorded is not a quality problem
            not_recorded.append(name)
            continue
        if finite.all():
            issues = _lead_issues(x, fs, hi, lo)
        else:
            partly.append(name)
            edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(np.int8), 0]))
            runs = list(zip(edges[::2], edges[1::2]))
            if len(runs) == 1 and runs[0][1] - runs[0][0] >= MIN_STRETCH_SECONDS * fs:
                a, b = runs[0]  # one stretch, as on a printout: judge what was recorded
                issues = _lead_issues(x[a:b], fs, hi, lo)
            else:  # fragments, holes or too little: the lead was not properly recorded
                issues = ["missing samples"]
        if issues:
            problems[name] = issues
    serious = [k for k, v in problems.items() if any(i in ("flat line (lead off?)", "missing samples", "implausible amplitude", "clipped") for i in v)]
    # baseline wander is removed by filtering, so it warns but never refuses on its own
    blocking = {k: [i for i in v if i != "baseline wander"] for k, v in problems.items()}
    n_blocking = sum(1 for v in blocking.values() if v)
    # thresholds scale with the leads present: 3 and 6 of 12 (as validated); 1 of 1 for a single-lead recording
    n_present = 12 - len(not_recorded)
    # the noise check looks above 40 Hz; below 250 Hz sampling that band is thin or gone, so noise can go unseen
    noise_check = "full" if fs >= 250 else ("limited" if fs >= 100 else "none")
    if n_present == 0:
        return {"verdict": "unreadable", "problems": {}, "n_leads_with_problems": 0, "not_recorded": not_recorded,
                "partly_recorded": partly, "noise_check": noise_check}
    unreadable = len(serious) >= max(1, int(np.ceil(0.25 * n_present))) or n_blocking >= max(1, int(np.ceil(0.5 * n_present)))
    verdict = "unreadable" if unreadable else ("usable" if problems else "good")
    return {"verdict": verdict, "problems": problems, "n_leads_with_problems": len(problems), "not_recorded": not_recorded,
            "partly_recorded": partly, "noise_check": noise_check}
