"""One person's median beat and the numbers read from it, in the frame both people are shown in.

Everything comes from the code the reading itself uses: measure_learned() for the intervals, criteria.referenced_beat()
for the beat (0.05-150 Hz, every beat referred to its own PR-segment level, so ST levels are true levels) and
criteria.lead_morphology() for the wave heights. Only the frame is new: time 0 is QRS onset, 250 Hz, from 400 ms before
to 720 ms after. Aligning on QRS onset (not on R) is what makes "40 ms wider" visible as 40 ms at the end of the QRS.
"""
from __future__ import annotations

import math

import numpy as np

from ..criteria import FS, beat_morphology, referenced_beat, usable_leads
from ..measure import LEADS

OUT_FS = 250
PRE_MS, POST_MS = 400, 720
N_PRE, N_POST = PRE_MS * OUT_FS // 1000, POST_MS * OUT_FS // 1000
LENGTH = N_PRE + N_POST  # 280 samples
ST_END_MS = 80.0  # ST is read from the end of the QRS to 80 ms later, T from there (criteria.lead_morphology)
P_END_MS = -20.0  # the P wave is read up to 20 ms before the QRS: the rest is the PR baseline itself
AMPS = ("p_mv", "r_mv", "s_mv", "q_mv", "st60_mv", "t_mv")


def _num(v):
    return float(v) if isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v)) else None


def to_frame(beat: np.ndarray, on: int) -> np.ndarray:
    """500 Hz beat [time, leads] -> [LENGTH, leads] at 250 Hz with QRS onset at index N_PRE (ends held if short)."""
    from scipy.signal import firwin

    step = FS // OUT_FS
    h = firwin(31, 100.0, fs=FS)  # below the new Nyquist (125 Hz); symmetric: no delay
    pad = 400
    x = np.pad(np.asarray(beat, float), ((pad, pad), (0, 0)), mode="edge")
    x = np.apply_along_axis(lambda c: np.convolve(c, h, mode="same"), 0, x)
    start = pad + on - N_PRE * step
    return x[start:start + LENGTH * step:step]


def intervals(m: dict) -> dict:
    """The intervals the reading shows; a value marked "check" is a measurement failure and becomes None."""
    check = set(m.get("check") or [])
    val = lambda k: None if k in check else _num(m.get(k))
    wrong_qt = bool({"qtc_bazett_ms", "qtc_fridericia_ms", "heart_rate_bpm"} & check)
    return {"heart_rate_bpm": val("heart_rate_bpm"), "pr_ms": val("pr_ms"), "qrs_ms": val("qrs_ms"),
            "qt_ms": None if wrong_qt else val("qt_ms"),
            "qtc_ms": None if wrong_qt else val("qtc_fridericia_ms"), "axis_deg": val("qrs_axis_deg")}


def p_probability(m: dict) -> float | None:
    return _num((m.get("delineation") or {}).get("p_waves_probability"))


def describe(sig: np.ndarray, fs: float, measurements: dict, quality: dict | None = None) -> dict:
    """sig: criteria.measurement_signal(). {"ok", "wave" [LENGTH, 12] mV, "amps" {name: [12]} (None where the lead
    cannot be read), "intervals", "bounds_ms" (from QRS onset), "unusable", "n_beats"} or {"ok": False, "reason"}."""
    b = referenced_beat(sig, fs, measurements)
    if not b["ok"]:
        return b
    why = usable_leads(sig, quality)
    morph = beat_morphology(b, why)["leads"]
    iv = intervals(measurements)
    amps = {k: [None] * 12 for k in AMPS}
    for j, name in enumerate(LEADS):
        d = morph[name]
        if d is None:
            continue
        amps["r_mv"][j], amps["s_mv"][j], amps["q_mv"][j] = _num(d["r_max_mv"]), _num(d["s_mv"]), _num(d["q_mv"])
        amps["st60_mv"][j], amps["t_mv"][j] = _num(d["st60_mv"]), _num(d["t_mv"])
        if iv["pr_ms"] is not None:
            a = max(0, b["on"] - int(round(iv["pr_ms"] * FS / 1000.0)))
            seg = b["beat"][a:b["on"] + int(P_END_MS * FS / 1000.0), j]
            if len(seg):
                amps["p_mv"][j] = float(seg[np.argmax(np.abs(seg))])
    qrs_end = (b["off"] - b["on"]) * 1000.0 / FS
    return {"ok": True, "wave": to_frame(b["beat"], b["on"]), "amps": amps, "intervals": iv,
            "bounds_ms": {"p_on": None if iv["pr_ms"] is None else -iv["pr_ms"], "qrs_on": 0.0, "qrs_off": qrs_end,
                          "t_off": iv["qt_ms"]},
            "unusable": {k: v for k, v in why.items() if v}, "n_beats": b["n_beats"]}
