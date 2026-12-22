"""Limb-electrode reversal checks: the swaps that silently change what a model reads.

Swapping limb electrodes changes the limb leads but leaves V1-V6 untouched (the Wilson terminal averages all three
limb electrodes), so beats are aligned on the chest leads and the limb leads are judged on that common median beat.

Signatures (textbook; e.g. Batchvarov et al., Europace 2007, "Incorrect electrode cable connection during
electrocardiographic recording"):
  left/right arm swapped:   lead I inverted: negative P wave and negative QRS (often with aVR positive)
  right arm/left leg swapped: lead II inverted: negative P wave and negative QRS
In sinus rhythm a negative P wave in I or II is otherwise rare (ectopic atrial rhythm, dextrocardia), which is what
makes these checks usable. Without P waves (atrial fibrillation) they have nothing real to go on and can fire on
fibrillatory waves, so validation reports catches on sinus rhythm only. The left arm/left leg swap is nearly
invisible on the ECG and is not checked.

The QRS onset comes from the chest leads alone (unchanged by any limb swap, and with small P waves), found by walking
back from the steepest QRS point until the activity stays low for 10 ms: the first quiet stretch before the QRS is the
PR segment, so the onset cannot land inside the P wave.

`swap` makes the reversed recordings for validation (kaggle/job_reversal.py).
"""
from __future__ import annotations

import numpy as np

from .measure import LEADS, _bandpass, _r_peaks, median_beat

# Tuned on PTB-XL training folds (results/lead_reversal.json, "chosen"); tests keep the two in sync.
DEFAULT_THRESHOLDS = {"p_mv": 0.05, "require_avr": False}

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
    try:
        beat, r0 = median_beat(x, r, fs)
    except ValueError:  # no beat far enough from both ends of the recording
        return None
    rr = float(np.median(np.diff(r))) / fs
    # QRS onset from the chest leads' spatial velocity
    v = np.abs(np.diff(beat[:, 6:], axis=0)).sum(axis=1)
    k = max(1, int(0.008 * fs))
    v = np.convolve(v, np.ones(k) / k, mode="same")
    peak = r0 - int(0.06 * fs) + int(np.argmax(v[r0 - int(0.06 * fs) : r0 + int(0.06 * fs)]))
    base_v = np.median(v[: int(0.10 * fs)])
    thr = base_v + 0.10 * (v[peak] - base_v)
    quiet, need, on = 0, max(1, int(0.010 * fs)), None
    for i in range(peak, max(0, peak - int(0.20 * fs)), -1):
        quiet = quiet + 1 if v[i] < thr else 0
        if quiet >= need:
            on = i + need
            break
    if on is None:
        return None
    # P wave: before the PR segment, at most 0.20 s back and never into the previous beat's T wave
    p_lo = on - int(min(0.20, 0.35 * rr) * fs)
    p_hi, b_lo = on - int(0.02 * fs), on - int(0.02 * fs)
    if p_lo < 0 or p_hi - p_lo < int(0.04 * fs):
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


# What each checked swap is, in the words and parts a page can draw it with. "lead": the lead whose inversion gave it
# away; "moves": where each limb lead's trace comes from after the swap (reading the algebra of _SWAPS back out).
SWAP_INFO = {
    "LA-RA": {
        "electrodes": ("LA", "RA"), "names": ("left arm", "right arm"), "pair": "left and right arm",
        "lead": "I",
        "note": ("Lead I looks inverted (negative P wave and QRS): the left and right arm electrodes may be swapped "
                 "(or, rarely, the heart is on the right side)."),
        "effect": ("With the arm electrodes swapped, lead I is upside down, leads II and III change places, and so do "
                   "aVR and aVL. The chest leads V1-V6 are unaffected, because they are measured against the average "
                   "of all three limb electrodes."),
        "other_cause": ("Dextrocardia, where the heart sits on the right, looks the same in the limb leads. The chest "
                        "leads tell the two apart: in dextrocardia the R wave fails to grow across V1-V6 as well."),
        "what_to_do": "Check that the arm electrodes are on the matching arms and record again.",
    },
    "RA-LL": {
        "electrodes": ("RA", "LL"), "names": ("right arm", "left leg"), "pair": "right arm and left leg",
        "lead": "II",
        "note": ("Lead II looks inverted (negative P wave and QRS): the right arm and left leg electrodes may be "
                 "swapped."),
        "effect": ("With the right arm and left leg electrodes swapped, lead II is upside down, leads I and III change "
                   "places and are inverted, and aVR and aVF change places. The chest leads V1-V6 are unaffected."),
        "other_cause": ("An ectopic atrial rhythm, which starts low in the atria, also turns the P wave in lead II "
                        "downwards without any electrode being wrong."),
        "what_to_do": "Check the right arm and left leg electrodes and record again.",
    },
}
# The left arm / left leg swap is deliberately absent: it is nearly invisible on the ECG (see this module's docstring),
# so naming it would be a guess. Nothing in the product claims to find it.


def _moves(kind: str) -> dict:
    """lead -> where its trace comes from after this swap, e.g. {"I": {"from": "I", "inverted": True}, ...}."""
    return {lead: {"from": src, "inverted": sign < 0} for lead, (src, sign) in _SWAPS[kind].items()}


AMBIGUOUS = ("We cannot tell which pair from this trace: after a right arm / left leg swap, lead I shows lead III "
             "upside down, which looks like swapped arms. Either way, check the limb electrodes and record again.")


def found(sig: np.ndarray, fs: int = 500, thresholds: dict | None = None) -> list[dict]:
    """Every suspected limb-electrode swap, with the electrodes to draw and the evidence (empty when none is suspected
    or the check cannot tell). The reading's words come from here, so a page and a sentence can never disagree.

    When both signatures fire they are both returned, each marked `"certain": False` with `AMBIGUOUS` as its reason:
    the two are not exclusive and no tie-break between them has been measured yet (reversal_eval.py pre-registers how
    one would have to prove itself). A page may draw one pair of wires only where `"certain"` is True."""
    if not all(np.isfinite(sig[:, LEADS.index(l)]).all() for l in ("I", "II", "aVR")):
        return []
    f = features(sig, fs)
    if f is None:
        return []
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    out = []
    for kind, suspected in zip(("LA-RA", "RA-LL"), rules(f, t["p_mv"], t["require_avr"])):
        if not suspected:
            continue
        i = SWAP_INFO[kind]
        lead = f[i["lead"]]
        out.append({"kind": kind, "electrodes": list(i["electrodes"]), "names": list(i["names"]), "lead": i["lead"],
                    "note": i["note"], "effect": i["effect"], "other_cause": i["other_cause"],
                    "pair": i["pair"], "what_to_do": i["what_to_do"], "moves": _moves(kind),
                    "evidence": {"lead": i["lead"], "p_mv": round(lead["p_mv"], 4), "qrs_mv": round(lead["qrs_mv"], 4),
                                 "p_below_mv": -float(t["p_mv"]), "require_avr": bool(t["require_avr"]),
                                 "avr_qrs_mv": round(f["aVR"]["qrs_mv"], 4)}})
    for s in out:
        s["certain"] = len(out) == 1
        s["uncertain_because"] = None if len(out) == 1 else AMBIGUOUS
    return out


def words(swaps: list[dict]) -> list[str]:
    """The sentences a reading shows for found() swaps: one per swap, or a single honest one when two both fit."""
    if len(swaps) <= 1:
        return [s["note"] for s in swaps]
    leads = " and ".join(f"lead {s['lead']}" for s in swaps)
    pairs = ", or the ".join(SWAP_INFO[s["kind"]]["pair"] for s in swaps)
    return [f"{leads[0].upper()}{leads[1:]} both look inverted, so two limb electrodes were probably swapped: either "
            f"the {pairs}. " + AMBIGUOUS]


def check(sig: np.ndarray, fs: int = 500, thresholds: dict | None = None) -> list[str]:
    """Plain-language warnings for likely limb-electrode swaps (empty when none is suspected or it cannot tell)."""
    return words(found(sig, fs, thresholds))
