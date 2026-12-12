"""Limb-electrode reversal checks: the swaps that silently change what a model reads.

Swapping limb electrodes changes the limb leads but leaves V1-V6 untouched (the Wilson terminal averages all three
limb electrodes), so beats are aligned on the chest leads and the limb leads are judged on that common median beat.

Signatures (textbook; e.g. Batchvarov et al., Europace 2007, "Incorrect electrode cable connection during
electrocardiographic recording"):
  left/right arm swapped:   lead I inverted: negative P wave and negative QRS (often with aVR positive)
  right arm/left leg swapped: lead II inverted: negative P wave and negative QRS
In sinus rhythm a negative P wave in I or II is otherwise rare (ectopic atrial rhythm, dextrocardia), which is what
makes these checks usable. Without P waves (atrial fibrillation) they cannot fire. The left arm/left leg swap is
nearly invisible on the ECG and is not checked.

`swap` makes the reversed recordings for validation (kaggle/job_reversal.py).
"""
from __future__ import annotations

import numpy as np

from .measure import LEADS, _bandpass, _r_peaks, median_beat

# Tuned on PTB-XL training folds (results/lead_reversal.json, "chosen"); tests keep the two in sync.
DEFAULT_THRESHOLDS = {"p_mv": 0.03, "require_avr": False}

_SWAPS = {
    # lead -> (source lead, sign) after the swap, from I = LA - RA, II = LL - RA, III = LL - LA
    "LA-RA": {"I": ("I", -1), "II": ("III", 1), "III": ("II", 1), "aVR": ("aVL", 1), "aVL": ("aVR", 1), "aVF": ("aVF", 1)},
    "RA-LL": {"I": ("III", -1), "II": ("II", -1), "III": ("I", -1), "aVR": ("aVF", 1), "aVL": ("aVL", 1), "aVF": ("aVR", 1)},
    "LA-LL": {"I": ("II", 1), "II": ("I", 1), "III": ("III", -1), "aVR": ("aVR", 1), "aVL": ("aVF", 1), "aVF": ("aVL", 1)},
}


def swap(sig: np.ndarray, kind: str) -> np.ndarray:
    """The recording as it would look with two limb electrodes swapped (kind: LA-RA, RA-LL or LA-LL)."""
    out = np.array(sig, copy=True)
    for lead, (src, sign) in _SWAPS[kind].items():
        out[:, LEADS.index(lead)] = sign * sig[:, LEADS.index(src)]
    return out


def features(sig: np.ndarray, fs: int = 500) -> dict | None:
    """Signed P-wave amplitude and mean QRS deflection (mV) per limb lead, from the median beat; None if no beats."""
    x = _bandpass(np.nan_to_num(np.asarray(sig, float)), fs)
    r = np.array([], int)
    for name in ("V5", "V4", "V6", "II"):  # chest leads first: limb swaps do not change them
        j = LEADS.index(name)
        if not np.isfinite(sig[:, j]).all() or np.ptp(x[:, j]) < 0.05:
            continue
        try:
            r = _r_peaks(x[:, j], fs)
        except Exception:
            r = np.array([], int)
        if len(r) >= 3:
            break
    if len(r) < 3:
        return None
    beat, r0 = median_beat(x, r, fs)
    # QRS onset from the spatial velocity, as in measure()
    v = np.abs(np.diff(beat, axis=0)).sum(axis=1)
    k = max(1, int(0.008 * fs))
    v = np.convolve(v, np.ones(k) / k, mode="same")
    lo, hi = r0 - int(0.12 * fs), r0 + int(0.16 * fs)
    base_v = np.median(v[: int(0.10 * fs)])
    above = np.where(v[lo:hi] > base_v + 0.06 * (v[lo:hi].max() - base_v))[0]
    if not len(above):
        return None
    on = lo + int(above[0])
    p_lo, p_hi, b_lo = on - int(0.24 * fs), on - int(0.03 * fs), on - int(0.02 * fs)
    if p_lo < 0:
        return None
    out = {}
    for lead in ("I", "II", "III", "aVR", "aVL", "aVF"):
        y = beat[:, LEADS.index(lead)]
        base = float(np.median(y[b_lo:on]))  # end of the PR segment
        seg = y[p_lo:p_hi] - base
        p = float(seg[np.argmax(np.abs(seg))])
        qrs = float(np.mean(y[on : on + int(0.10 * fs)] - base))
        out[lead] = {"p_mv": p, "qrs_mv": qrs}
    return out


def rules(f: dict, p_mv: float, require_avr: bool = False) -> tuple[bool, bool]:
    """(left/right arm swap suspected, right arm/left leg swap suspected) from features().

    require_avr adds "aVR QRS positive" to the arm-swap rule. After the swap aVR shows the old aVL, which is often
    small or negative, so this costs catches; validation decides whether the fewer false alarms are worth it."""
    arms = f["I"]["p_mv"] < -p_mv and f["I"]["qrs_mv"] < 0 and (f["aVR"]["qrs_mv"] > 0 or not require_avr)
    arm_leg = f["II"]["p_mv"] < -p_mv and f["II"]["qrs_mv"] < 0
    return bool(arms), bool(arm_leg)


def check(sig: np.ndarray, fs: int = 500, thresholds: dict | None = None) -> list[str]:
    """Plain-language warnings for likely limb-electrode swaps (empty when none is suspected or it cannot tell)."""
    if not all(np.isfinite(sig[:, LEADS.index(l)]).all() for l in ("I", "II", "aVR")):
        return []
    f = features(sig, fs)
    if f is None:
        return []
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    arms, arm_leg = rules(f, t["p_mv"], t["require_avr"])
    found = []
    if arms:
        found.append("Lead I looks inverted (negative P wave and QRS): the left and right arm "
                     "electrodes may be swapped (or, rarely, the heart is on the right side).")
    if arm_leg:
        found.append("Lead II looks inverted (negative P wave and QRS): the right arm and left leg electrodes may be "
                     "swapped.")
    return found
