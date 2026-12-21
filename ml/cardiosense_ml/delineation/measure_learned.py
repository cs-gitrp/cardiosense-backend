"""measure_learned(): measure.measure() with learned wave boundaries (same output keys, plus "delineation").

Heart rate, RR and the beat count come from the classical pipeline unchanged (the same R peaks). PR, QRS and QT
come from the delineation model's boundaries on the 12-lead median beat; QTc and the QRS axis follow from them.

mode="learned": always the model's boundaries (when the model can run at all).
mode="hybrid":  per interval, the model's value unless the model is unsure (its uncertainty, in ms, above the
                threshold chosen on PTB-XL fold 9), then the classical value. Thresholds live in
                weights/delinnet.json, written from results/delineation/hybrid_rule.json (a test keeps them equal).
The model runs only where it was validated: all 12 leads recorded, sampled at >= 250 Hz, a median beat available.
Anything else falls back to the classical measurements and says so in result["delineation"]["reason"].
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..measure import DEFAULT_PARAMS, LEADS, _bandpass, _p_onset_offset, median_beat, measure, plausibility
from . import BOUNDARIES
from .beat import FS, PRE, normalise, prepare, to_fs
from .model import decode

WEIGHTS = Path(__file__).parent / "weights"
MODEL = WEIGHTS / "delinnet.onnx"
INTERVALS = {"pr_ms": ("p_on", "qrs_on"), "qrs_ms": ("qrs_on", "qrs_off"), "qt_ms": ("qrs_on", "t_off")}


@lru_cache(maxsize=2)
def _session(path: str):
    from ..ort_session import ort_session

    return ort_session(path, threads=0)  # 0: ONNX Runtime's default thread count, as before


@lru_cache(maxsize=2)
def model_card(path: str = str(MODEL)) -> dict:
    p = Path(path).with_suffix(".json")
    return json.loads(p.read_text()) if p.exists() else {}


def onnx_runner(path: str | Path = MODEL):
    sess = _session(str(path))

    def run(x: np.ndarray):  # x [12, L] -> ([7, L], p_logit)
        o, p = sess.run(None, {"beat": x[None].astype(np.float32)})
        return o[0], float(p[0, 0])

    return run


def delineate(beat: np.ndarray, runner=None) -> dict:
    """Median beat [LENGTH, 12] mV (R at PRE) -> decoded boundaries (samples), spreads, P-wave probability."""
    run = runner or onnx_runner()
    out, p_logit = run(normalise(beat))
    return decode(out, p_logit)


def learned_intervals(d: dict) -> tuple[dict, dict]:
    """Intervals (ms) and their uncertainty (ms) from decode() output. PR is NaN when the model sees no P waves."""
    ms = 1000.0 / FS
    vals, unc = {}, {}
    for k, (a, b) in INTERVALS.items():
        vals[k] = (d["pos"][b] - d["pos"][a]) * ms
        unc[k] = float(np.hypot(d["spread"][a], d["spread"][b]) * ms)
    if d["p_present"] < 0.5 or not (60 <= vals["pr_ms"] <= 400):  # same PR range rule as measure()
        vals["pr_ms"] = np.nan
    # on a trace it cannot make sense of, the model can put an end before its start: that is no measurement at all
    if not vals["qrs_ms"] > 0:
        vals["qrs_ms"] = vals["qt_ms"] = np.nan
    elif not vals["qt_ms"] > vals["qrs_ms"]:
        vals["qt_ms"] = np.nan
    return vals, unc


def _axis(beat: np.ndarray, on: int, off: int) -> float:
    area = lambda name: float((beat[on:off, LEADS.index(name)] - beat[on, LEADS.index(name)]).sum())
    return float(np.degrees(np.arctan2(area("aVF"), area("I"))))


def combine(classical: dict, prep: dict | None, d: dict | None, mode: str = "hybrid",
            thresholds: dict | None = None, reason: str | None = None) -> dict:
    """Merge classical measurements with the model's (d = delineate() output). Pure function, used by the
    evaluation too, so the numbers reported are the numbers the product computes."""
    if not classical.get("ok"):
        return classical
    out = {k: v for k, v in classical.items() if k != "check"}
    info = {"mode": mode, "model": model_card().get("version"), "source": {k: "classical" for k in INTERVALS}}
    if d is None:
        info["reason"] = reason or "model not run"
        out["delineation"] = info
        out["check"] = plausibility(out)
        return out
    thr = thresholds if thresholds is not None else model_card().get("hybrid_thresholds_ms", {})
    vals, unc = learned_intervals(d)
    for k in INTERVALS:
        use_learned = mode == "learned"
        if mode == "hybrid":
            classical_ok = classical.get(k) is not None and np.isfinite(classical.get(k, np.nan))
            t = thr.get(k)  # None (JSON null) = never fall back; 0 = always the classical value
            # a missing learned value (e.g. "no P waves") counts as the most uncertain, so the threshold decides
            u = unc[k] if np.isfinite(vals[k]) else np.inf
            use_learned = not (u > (np.inf if t is None else float(t)) and classical_ok)
            if t is not None and float(t) == 0.0 and classical_ok:
                use_learned = False
        if use_learned:
            out[k] = vals[k]
            info["source"][k] = "learned"
    rr = classical["rr_ms"] / 1000.0
    qt = out["qt_ms"]
    out["qtc_bazett_ms"] = qt / np.sqrt(rr) if np.isfinite(qt) else np.nan
    out["qtc_fridericia_ms"] = qt / np.cbrt(rr) if np.isfinite(qt) else np.nan
    if info["source"]["qrs_ms"] == "learned" and out.get("qrs_axis_deg") is not None:
        on, off = int(round(d["pos"]["qrs_on"])), int(round(d["pos"]["qrs_off"]))
        if off > on:
            out["qrs_axis_deg"] = _axis(prep["beat"], on, off)
    info.update({
        "learned_ms": {k: (None if not np.isfinite(v) else float(v)) for k, v in vals.items()},
        "uncertainty_ms": unc, "thresholds_ms": thr if mode == "hybrid" else None,
        "boundaries_ms_from_r": {k: float((d["pos"][k] - PRE) * 1000.0 / FS) for k in BOUNDARIES},
        "p_waves_probability": d["p_present"],
    })
    out["delineation"] = info
    out["check"] = plausibility(out)
    return out


def can_run(sig: np.ndarray, fs: float) -> str | None:
    """None if the model may run on this recording, else the reason it may not."""
    if fs < 250:
        return f"sampled at {fs:g} Hz; the boundary model was validated at 500 Hz"
    missing = [LEADS[j] for j in range(12) if not np.isfinite(np.asarray(sig[:, j], float)).any()]
    if missing:
        return "the boundary model needs all 12 leads (missing: " + ", ".join(missing) + ")"
    return None


def measure_learned(sig: np.ndarray, fs: int = 500, mode: str = "hybrid", params: dict | None = None,
                    runner=None, thresholds: dict | None = None) -> dict:
    """sig: [time, 12] mV, standard lead order. Same keys as measure.measure(), plus "delineation"."""
    if mode not in ("hybrid", "learned"):
        raise ValueError("mode must be 'hybrid' or 'learned'")
    classical = measure(sig, fs, params)
    if not classical.get("ok"):
        return classical
    why = can_run(sig, fs)
    if why:
        return combine(classical, None, None, mode, thresholds, reason=why)
    prep = prepare(sig, fs)
    if not prep["ok"]:
        return combine(classical, None, None, mode, thresholds, reason=prep["reason"])
    try:
        d = delineate(prep["beat"], runner)
    except Exception as e:  # never take the measurements down with the model
        return combine(classical, None, None, mode, thresholds, reason=f"model failed: {type(e).__name__}")
    return combine(classical, prep, d, mode, thresholds)


def classical_boundaries(sig: np.ndarray, fs: int = 500, params: dict | None = None) -> dict:
    """The boundaries measure.measure() uses internally, in ms from R (it reports only intervals).

    A step-by-step mirror of measure(); tests/test_delineation.py checks that the intervals computed from these
    boundaries equal measure()'s on real ECGs, so the two cannot drift apart unnoticed.
    """
    prm = {**DEFAULT_PARAMS, **(params or {})}
    sig = np.asarray(sig, float)
    x = _bandpass(np.nan_to_num(sig), fs)
    from .beat import r_peaks

    r = r_peaks(x, fs)
    nan = {k: np.nan for k in BOUNDARIES}
    if len(r) < 3:
        return nan
    rr = float(np.median(np.diff(r))) / fs
    beat, r0 = median_beat(x, r, fs)
    v = np.abs(np.diff(beat, axis=0)).sum(axis=1)
    v = np.convolve(v, np.ones(max(1, int(0.008 * fs))) / max(1, int(0.008 * fs)), mode="same")
    base = np.median(v[: int(0.10 * fs)])
    lo, hi = r0 - int(0.12 * fs), r0 + int(0.16 * fs)
    peak = v[lo:hi].max()
    thr = base + prm["qrs_thr"] * (peak - base)
    above = np.where(v[lo:hi] > thr)[0]
    if not len(above):
        return nan
    on, off = lo + int(above[0]), lo + int(above[-1]) + 1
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
    recorded = {LEADS[j] for j in range(12) if np.isfinite(sig[:, j]).any()}
    p_on = np.nan
    for name in ("II", "I"):
        if name in recorded:
            try:
                p_on = _p_onset_offset(x[:, LEADS.index(name)], r, fs)
            except Exception:
                p_on = np.nan
            if np.isfinite(p_on):
                break
    ms = 1000.0 / fs
    pr = ((on - r0) - p_on) * ms if np.isfinite(p_on) else np.nan
    return {"p_on": p_on * ms if np.isfinite(pr) and 60 <= pr <= 400 else np.nan, "qrs_on": (on - r0) * ms,
            "qrs_off": (off - r0) * ms, "t_off": (t_end - r0) * ms if np.isfinite(t_end) else np.nan}


__all__ = ["measure_learned", "combine", "delineate", "learned_intervals", "classical_boundaries", "can_run", "to_fs"]
