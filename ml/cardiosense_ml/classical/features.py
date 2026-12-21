"""The classical reader's inputs: named measurements of a 12-lead ECG, all computed here from the raw signal.

THE SERVING RULE (why this file exists). PTB-XL+ publishes measurements from GE's 12SL, Glasgow's Uni-G and ECGDeli
for every PTB-XL record, and a model trained on them would look good on paper. None of those programs can run on a
visitor's ECG here, so such a model could never be served. The served reader therefore uses only what this module
computes from the signal, with the same functions the API already runs (measure_learned, criteria's median beat and wave
morphology), and training calls this same function on PTB-XL: there is one code path, so training and serving cannot
drift apart. Models on PTB-XL+ are trained only as an offline reference, to say how much that rule costs.

Not used, on purpose: age and sex (an upload often has neither, and they are not in the signal), signal-quality values
(they describe the recording, not the heart), and anything the deep model outputs (it would not be a second reader).

A measurement that could not be made is NaN (a lead off, no P waves, a value marked "check"), never zero; the trees
learned what to do with a missing value from the same gaps in the training records.
"""
from __future__ import annotations

import math

import numpy as np

from .. import criteria
from ..measure import LEADS

VERSION = "1"
FS = criteria.FS
J = {name: k for k, name in enumerate(LEADS)}

# Kors et al., Eur Heart J 1990: X, Y, Z from I, II, V1-V6 (the same matrix as the website's See room)
KORS_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
KORS = np.array([[0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],
                 [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
                 [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31]])

TERRITORY = {"inferior": ("II", "III", "aVF"), "anterior": ("V1", "V2", "V3", "V4"),
             "lateral": ("I", "aVL", "V5", "V6")}

# ---------------------------------------------------------------------------------------------- names and plain words
# name -> (words, unit, group). Contributions of one group are added up before a reason is written, so three
# versions of the QT interval do not appear as three reasons.
_GLOBAL = {
    "heart_rate_bpm": ("heart rate", "bpm", "rate"),
    "pr_ms": ("PR interval", "ms", "pr"),
    "qrs_ms": ("QRS", "ms", "qrs_width"),
    "qt_ms": ("QT interval", "ms", "qt"),
    "qtc_bazett_ms": ("QTc (Bazett)", "ms", "qt"),
    "qtc_fridericia_ms": ("QTc (Fridericia)", "ms", "qt"),
    "p_waves_pct": ("certainty that P waves are there", "%", "p_waves"),
    "qrs_axis_deg": ("QRS axis", "degrees", "axis"),
    "t_axis_deg": ("T-wave axis", "degrees", "t_axis"),
    "p_axis_deg": ("P-wave axis", "degrees", "p_axis"),
    "qrs_t_frontal_deg": ("angle between QRS and T (frontal)", "degrees", "qrs_t"),
    "qrs_t_spatial_deg": ("angle between QRS and T (3D)", "degrees", "qrs_t"),
    "qrs_vector_mv": ("largest QRS vector", "mV", "voltage"),
    "t_vector_mv": ("largest T vector", "mV", "t_size"),
    "rr_cv_pct": ("beat-to-beat variation", "%", "regularity"),
    "rr_rmssd_pct": ("change from one beat to the next", "%", "regularity"),
    "rr_min_pct": ("shortest gap between beats", "% of the usual gap", "early_beats"),
    "rr_max_pct": ("longest gap between beats", "% of the usual gap", "pauses"),
    "early_beats": ("early beats", "in this recording", "early_beats"),
    "late_beats": ("late beats", "in this recording", "pauses"),
    "rr_alternation_pct": ("alternating short and long gaps", "%", "early_beats"),
    "beat_match_min_pct": ("match of the most different beat with the usual one", "%", "odd_beats"),
    "beat_match_median_pct": ("match of a typical beat with the usual one", "%", "odd_beats"),
    "odd_beats": ("beats with a different shape", "in this recording", "odd_beats"),
    "atrial_rms_V1_mv": ("activity left between beats in V1", "mV", "atrial"),
    "atrial_rms_II_mv": ("activity left between beats in II", "mV", "atrial"),
    "atrial_freq_V1_hz": ("rhythm of the activity between beats in V1", "Hz", "atrial"),
    "atrial_peak_V1_pct": ("regularity of the activity between beats in V1", "%", "atrial"),
    "spike_mv": ("sharpest spike just before the QRS", "mV", "spike"),
    "spike_rel": ("spike before the QRS against the QRS itself", "times", "spike"),
    "sokolow_mv": ("S in V1 plus R in V5 or V6", "mV", "voltage"),
    "cornell_mv": ("R in aVL plus S in V3", "mV", "voltage"),
    "limb_height_mv": ("tallest QRS in the limb leads", "mV", "voltage"),
    "chest_height_mv": ("tallest QRS in the chest leads", "mV", "voltage"),
    "qrs_sum_mv": ("QRS heights of all 12 leads added up", "mV", "voltage"),
    "rs_ratio_V1": ("R to S ratio in V1", "", "r_progression"),
    "transition_lead": ("chest lead where R first passes S (7: none)", "", "r_progression"),
    "r_sum_V1_V3_mv": ("R waves in V1 to V3 added up", "mV", "r_progression"),
    "p_terminal_V1_mv_ms": ("late negative part of the P wave in V1", "mV ms", "p_shape"),
    "st_low_leads": ("leads with a lowered ST segment", "of 12", "st_count"),
    "st_high_leads": ("leads with a raised ST segment", "of 12", "st_count"),
    "t_inverted_leads": ("leads with an upside-down T wave", "of 10", "t_count"),
    "t_flat_leads": ("leads with a flat T wave", "of 10", "t_count"),
    "q_leads": ("leads with a Q wave of 30 ms or more", "of 10", "q_count"),
}
for _t in TERRITORY:
    _GLOBAL[f"st60_{_t}_mv"] = (f"ST level, {_t} leads", "mV", f"st_{_t}")
    _GLOBAL[f"t_{_t}_mv"] = (f"T wave, {_t} leads", "mV", f"t_{_t}")
    _GLOBAL[f"q_{_t}_ms"] = (f"Q waves, {_t} leads", "ms", f"q_{_t}")

_PER_LEAD = {  # key -> (words, unit, group)
    "q_mv": ("Q wave depth in {l}", "mV", "q_{l}"),
    "q_ms": ("Q wave width in {l}", "ms", "q_{l}"),
    "r_mv": ("R wave in {l}", "mV", "r_{l}"),
    "r_ms": ("R wave width in {l}", "ms", "r_{l}"),
    "s_mv": ("S wave in {l}", "mV", "s_{l}"),
    "s_ms": ("S wave width in {l}", "ms", "s_{l}"),
    "terminal_s_ms": ("last S wave width in {l}", "ms", "s_{l}"),
    "r_prime_mv": ("second R wave in {l}", "mV", "r_prime_{l}"),
    "r_peak_time_ms": ("time to the R peak in {l}", "ms", "r_{l}"),
    "n_waves": ("number of waves in the QRS in {l}", "", "qrs_shape_{l}"),
    "qrs_p2p_mv": ("QRS height in {l}", "mV", "qrs_size_{l}"),
    "qrs_net_mv": ("net QRS direction in {l}", "mV", "qrs_size_{l}"),
    "st_j_mv": ("ST level at the J point in {l}", "mV", "st_{l}"),
    "st60_mv": ("ST level in {l}", "mV", "st_{l}"),
    "st_slope_mv": ("ST slope in {l}", "mV over 60 ms", "st_{l}"),
    "t_mv": ("T wave in {l}", "mV", "t_{l}"),
    "t_min_mv": ("lowest part of the T wave in {l}", "mV", "t_{l}"),
    "t_max_mv": ("highest part of the T wave in {l}", "mV", "t_{l}"),
    "p_max_mv": ("P wave height in {l}", "mV", "p_{l}"),
    "p_min_mv": ("P wave dip in {l}", "mV", "p_{l}"),
}

INFO: dict[str, tuple[str, str, str]] = dict(_GLOBAL)
for _l in LEADS:
    for _k, (_w, _u, _g) in _PER_LEAD.items():
        _base, _, _unit = _k.rpartition("_")
        INFO[f"{_base}_{_l}_{_unit}" if _unit in ("mv", "ms") else f"{_k}_{_l}"] = (_w.format(l=_l), _u, _g.format(l=_l))
NAMES: tuple[str, ...] = tuple(INFO)


def _lead_key(key: str, lead: str) -> str:
    base, _, unit = key.rpartition("_")
    return f"{base}_{lead}_{unit}" if unit in ("mv", "ms") else f"{key}_{lead}"


# ------------------------------------------------------------------------------------------------------- small helpers
def _f(v) -> float:
    return float(v) if v is not None and math.isfinite(float(v)) else math.nan


def _ms(n: float) -> int:
    return int(round(n * FS / 1000.0))


def _angle(x: float, y: float) -> float:
    return math.degrees(math.atan2(y, x)) if math.hypot(x, y) > 1e-9 else math.nan


def _between(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return math.nan if na < 1e-9 or nb < 1e-9 else math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1, 1))))


def _nan(fn, values) -> float:
    v = [x for x in values if math.isfinite(x)]
    return float(fn(v)) if v else math.nan


# ------------------------------------------------------------------------------------------------------- the pieces
def _intervals(m: dict, out: dict) -> None:
    check = set(m.get("check") or [])  # outside the plausible range: a measurement failure, not a value to learn from
    for k in ("heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "qrs_axis_deg"):
        out[k] = math.nan if k in check else _f(m.get(k))
    if "qtc_bazett_ms" in check:
        out["qt_ms"] = out["qtc_fridericia_ms"] = math.nan
    p = (m.get("delineation") or {}).get("p_waves_probability")
    out["p_waves_pct"] = math.nan if p is None else 100.0 * _f(p)


def _rhythm(r: np.ndarray, beats: np.ndarray, on: int, off: int, out: dict) -> None:
    rr = np.diff(r) / FS
    med = float(np.median(rr))
    out["rr_cv_pct"] = 100.0 * float(rr.std() / rr.mean())
    out["rr_min_pct"], out["rr_max_pct"] = 100.0 * float(rr.min() / med), 100.0 * float(rr.max() / med)
    out["early_beats"], out["late_beats"] = float((rr < 0.8 * med).sum()), float((rr > 1.2 * med).sum())
    d1 = np.abs(np.diff(rr))
    out["rr_rmssd_pct"] = 100.0 * float(np.sqrt((d1 ** 2).mean()) / rr.mean()) if len(d1) else math.nan
    if len(rr) >= 4:  # bigeminy: neighbours differ, every second one is alike
        out["rr_alternation_pct"] = 100.0 * float((d1.mean() - np.abs(rr[2:] - rr[:-2]).mean()) / rr.mean())
    # every beat's QRS (all leads at once) against the median beat's
    a, b = max(0, on - _ms(20)), off + _ms(60)
    seg = beats[:, a:b, :]
    ref = np.median(seg, axis=0).ravel()
    ref = ref - ref.mean()
    flat = seg.reshape(len(seg), -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    den = np.linalg.norm(flat, axis=1) * np.linalg.norm(ref)
    corr = np.where(den > 1e-9, flat @ ref / np.maximum(den, 1e-9), 0.0)
    out["beat_match_min_pct"] = 100.0 * float(corr.min())
    out["beat_match_median_pct"] = 100.0 * float(np.median(corr))
    out["odd_beats"] = float((corr < 0.8).sum())


def _atrial(x: np.ndarray, beat: np.ndarray, r: np.ndarray, r0: int, usable: dict, out: dict) -> None:
    """What is left between beats once the usual beat is taken away (fibrillation and flutter waves are not locked to
    the QRS, sinus P waves are). x: the 0.5-40 Hz signal, beat: its median beat."""
    from scipy.signal import welch

    res, keep = np.zeros_like(x), np.zeros(len(x), bool)
    rr = np.diff(r)
    for k, rk in enumerate(r):
        before = rr[k - 1] if k else rr[0]
        after = rr[k] if k < len(rr) else rr[-1]
        a = max(0, rk - min(r0, int(0.35 * before)))
        b = min(len(x), rk + min(len(beat) - r0, int(0.65 * after)))
        if b <= a:
            continue
        res[a:b] = x[a:b] - beat[a - rk + r0: b - rk + r0]
        keep[a:b] = True
        res[max(0, rk - _ms(60)): rk + _ms(80)] = 0.0  # the QRS itself never cancels perfectly
        keep[max(0, rk - _ms(60)): rk + _ms(80)] = False
    for lead in ("V1", "II"):
        if usable[lead] is not None or keep.sum() < FS:
            continue
        y = res[:, J[lead]]
        out[f"atrial_rms_{lead}_mv"] = float(np.sqrt((y[keep] ** 2).mean()))
        if lead == "V1":
            f, p = welch(y, fs=FS, nperseg=min(1024, len(y)), nfft=4096)
            band = (f >= 3) & (f <= 12)
            if p[band].sum() > 0:
                pk = float(f[band][np.argmax(p[band])])
                out["atrial_freq_V1_hz"] = pk
                out["atrial_peak_V1_pct"] = 100.0 * float(p[(f >= pk - 0.5) & (f <= pk + 0.5) & band].sum() / p[band].sum())


def _spike(raw: np.ndarray, r: np.ndarray, r0: int, on: int, off: int, out: dict) -> None:
    """Pacing spikes: the sharpest corner (second difference, all leads added) just before the QRS."""
    d2 = np.abs(np.diff(raw, n=2, axis=0)).sum(axis=1)
    pre, rel = [], []
    for rk in r:
        a, b = rk - r0 + on - _ms(100), rk - r0 + on + _ms(10)
        c = rk - r0 + off
        if a < 0 or c >= len(d2):
            continue
        s, q = float(d2[a:b].max()), float(np.percentile(d2[b:c], 90)) if c > b else math.nan
        pre.append(s)
        if math.isfinite(q) and q > 1e-6:
            rel.append(s / q)
    if pre:
        out["spike_mv"] = float(np.median(pre))
    if rel:
        out["spike_rel"] = float(np.median(rel))


def _per_lead(beat: np.ndarray, on: int, off: int, p_on: int | None, rr_s: float, usable: dict, out: dict) -> dict:
    """The criteria's own wave morphology per lead, plus T and P extremes. Returns {lead: morphology or None}."""
    morph = {}
    t_a, t_b = off + _ms(80), min(len(beat), off + int(round(min(0.45, 0.6 * rr_s) * FS)))
    p_a = p_on if p_on is not None else on - _ms(200)
    p_a, p_b = max(0, p_a), on - _ms(20)
    for lead in LEADS:
        if usable[lead] is not None:
            morph[lead] = None
            continue
        y = beat[:, J[lead]]
        m = morph[lead] = criteria.lead_morphology(y, on, off, FS, rr_s)
        put = lambda key, v, lead=lead: out.__setitem__(_lead_key(key, lead), _f(v))
        for key in ("q_mv", "q_ms", "r_mv", "r_ms", "s_mv", "s_ms", "terminal_s_ms", "r_prime_mv", "r_peak_time_ms",
                    "n_waves", "qrs_p2p_mv", "st_j_mv", "st60_mv", "t_mv"):
            put(key, m[key])
        put("qrs_net_mv", float(y[on:off + 1].mean()))
        if m["st60_mv"] is not None:
            put("st_slope_mv", m["st60_mv"] - m["st_j_mv"])
        if t_b > t_a:
            put("t_min_mv", y[t_a:t_b].min())
            put("t_max_mv", y[t_a:t_b].max())
        if p_b > p_a:
            put("p_max_mv", y[p_a:p_b].max())
            put("p_min_mv", y[p_a:p_b].min())
    return morph


def _vectors(beat: np.ndarray, on: int, off: int, p_on: int | None, rr_s: float, usable: dict, out: dict) -> None:
    t_a, t_b = off + _ms(80), min(len(beat), off + int(round(min(0.45, 0.6 * rr_s) * FS)))
    if usable["I"] is None and usable["aVF"] is None:
        mean = lambda a, b, l: float(beat[a:b, J[l]].mean()) if b > a else math.nan
        t = (mean(t_a, t_b, "I"), mean(t_a, t_b, "aVF"))
        out["t_axis_deg"] = _angle(*t)
        q = (mean(on, off, "I"), mean(on, off, "aVF"))
        out["qrs_t_frontal_deg"] = _between(np.array(q), np.array(t))
        if p_on is not None and on - _ms(20) > p_on:
            out["p_axis_deg"] = _angle(mean(p_on, on - _ms(20), "I"), mean(p_on, on - _ms(20), "aVF"))
    if all(usable[l] is None for l in KORS_LEADS):
        v = beat[:, [J[l] for l in KORS_LEADS]] @ KORS.T
        out["qrs_t_spatial_deg"] = _between(v[on:off].mean(axis=0), v[t_a:t_b].mean(axis=0))
        out["qrs_vector_mv"] = float(np.linalg.norm(v[on:off + 1], axis=1).max())
        out["t_vector_mv"] = float(np.linalg.norm(v[t_a:t_b], axis=1).max())


def _summaries(out: dict, beat: np.ndarray, on: int, p_on: int | None, usable: dict) -> None:
    g = lambda key, lead: out.get(_lead_key(key, lead), math.nan)
    rmax = lambda l: max(g("r_mv", l), g("r_prime_mv", l))
    out["sokolow_mv"] = g("s_mv", "V1") + max(rmax("V5"), rmax("V6"))
    out["cornell_mv"] = rmax("aVL") + g("s_mv", "V3")
    heights = {l: g("qrs_p2p_mv", l) for l in LEADS}
    out["limb_height_mv"] = _nan(max, [heights[l] for l in criteria.LIMB])
    out["chest_height_mv"] = _nan(max, [heights[l] for l in criteria.CHEST])
    out["qrs_sum_mv"] = float(sum(heights.values()))
    out["rs_ratio_V1"] = min(20.0, rmax("V1") / max(g("s_mv", "V1"), 0.03)) if math.isfinite(g("s_mv", "V1")) else math.nan
    chest = [(rmax(l), g("s_mv", l)) for l in criteria.CHEST]
    if all(math.isfinite(a) and math.isfinite(b) for a, b in chest):
        out["transition_lead"] = float(next((i + 1 for i, (a, b) in enumerate(chest) if a > b), 7))
    out["r_sum_V1_V3_mv"] = rmax("V1") + rmax("V2") + rmax("V3")
    if p_on is not None and usable["V1"] is None and on - _ms(20) > p_on:
        y = beat[p_on: on - _ms(20), J["V1"]]
        late = y[len(y) // 2:]
        out["p_terminal_V1_mv_ms"] = float(-np.minimum(late, 0).sum() * 1000.0 / FS)
    ten = [l for l in LEADS if l not in ("aVR", "V1")]
    st, t = [g("st60_mv", l) for l in LEADS], [g("t_mv", l) for l in ten]
    count = lambda vals, cond: float(sum(cond(v) for v in vals if math.isfinite(v))) if any(map(math.isfinite, vals)) else math.nan
    out["st_low_leads"] = count(st, lambda v: v <= -0.05)
    out["st_high_leads"] = count(st, lambda v: v >= 0.1)
    out["t_inverted_leads"] = count(t, lambda v: v <= -0.1)
    out["t_flat_leads"] = count(t, lambda v: abs(v) < 0.1)
    out["q_leads"] = count([g("q_ms", l) for l in ten], lambda v: v >= 30)
    for terr, leads in TERRITORY.items():
        out[f"st60_{terr}_mv"] = _nan(np.mean, [g("st60_mv", l) for l in leads])
        out[f"t_{terr}_mv"] = _nan(np.mean, [g("t_mv", l) for l in leads])
        out[f"q_{terr}_ms"] = _nan(np.mean, [g("q_ms", l) for l in leads])


# ------------------------------------------------------------------------------------------------------- the whole
def extract(sig: np.ndarray, fs: float, measurements: dict, quality: dict | None = None) -> dict:
    """{"ok": True, "values": {name: float, NaN where it could not be measured}} or {"ok": False, "reason"}.

    sig, fs: criteria.measurement_signal(ecg). measurements: measure_learned(sig, fs). quality: measure.quality(sig,
    fs). These are the three things the API has already computed for every reading."""
    if fs < 250:
        return {"ok": False, "reason": f"recorded at {fs:g} Hz; the measurements need at least 250 Hz"}
    if not (measurements or {}).get("ok"):
        return {"ok": False, "reason": (measurements or {}).get("reason") or "no measurements"}
    if "qrs_ms" in (measurements.get("check") or []):
        return {"ok": False, "reason": "the start and end of the QRS could not be measured reliably"}
    mb = criteria.morphology_beat(sig, fs)
    if not mb["ok"]:
        return {"ok": False, "reason": mb["reason"]}
    bnd = criteria._boundaries(measurements, mb)
    if bnd is None:
        return {"ok": False, "reason": "the start and end of the QRS were not found"}
    on, off, _ = bnd
    prep, r0 = mb["prep"], mb["r0"]
    lo, hi = on + _ms(criteria.BASELINE_MS[0]), on + _ms(criteria.BASELINE_MS[1])
    beats = mb["beats"] - mb["beats"][:, lo:hi + 1, :].mean(axis=1, keepdims=True)  # as criteria.morphology()
    beat = np.median(beats, axis=0)
    usable = criteria.usable_leads(sig, quality)  # lead -> None (fine) or why not
    d = measurements.get("delineation") or {}
    p_rel = (d.get("boundaries_ms_from_r") or {}).get("p_on")
    has_p = math.isfinite(_f(measurements.get("pr_ms"))) and p_rel is not None and (d.get("p_waves_probability") or 0) >= 0.5
    p_on = max(0, r0 + _ms(p_rel)) if has_p else None
    if p_on is not None and p_on >= on - _ms(20):
        p_on = None

    out = dict.fromkeys(NAMES, math.nan)
    _intervals(measurements, out)
    _rhythm(prep["r"], beats, on, off, out)
    _atrial(prep["x"], prep["beat"], prep["r"], r0, usable, out)
    from ..delineation.beat import to_fs

    _spike(np.nan_to_num(to_fs(sig, fs)), prep["r"], r0, on, off, out)
    _per_lead(beat, on, off, p_on, prep["rr_s"], usable, out)
    _vectors(beat, on, off, p_on, prep["rr_s"], usable, out)
    _summaries(out, beat, on, p_on, usable)
    return {"ok": True, "values": out}


def vector(values: dict) -> np.ndarray:
    """[features] float32 in the fixed order NAMES: what the trees are trained on and served with."""
    v = np.array([values[n] for n in NAMES], np.float64)
    v[~np.isfinite(v)] = np.nan
    return v.astype(np.float32)
