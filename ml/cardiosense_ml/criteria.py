"""Textbook criteria: per-lead QRS/ST morphology on the median beat, and published ECG rules applied to it.

Every rule returns {"rule", "name", "status": "met" | "not_met" | "not_measurable", "values", "source", "statements"}
(plus "reason" when not measurable). Thresholds are the published ones, fixed before any data were seen and never
tuned: AHA/ACCF/HRS 2009 recommendations for the standardization and interpretation of the ECG (Part III
intraventricular conduction, Surawicz et al.; Part IV ST/T/U and QT, Rautaharju et al.; Part V hypertrophy, Hancock
et al.; Part VI acute ischaemia/infarction, Wagner et al.) and the Fourth Universal Definition of Myocardial
Infarction (Thygesen et al., 2018) for Q waves and ST deviation.

Three-valued logic. A rule is "met" when the leads that were measured already prove it, "not_met" when they already
disprove it, and "not_measurable" otherwise: a missing, partly recorded or unreadable lead, a value that could not be
measured, or a sex- or age-specific threshold whose answer depends on what is not known (unknown sex counts as both
sexes: met only if met for both). A missing lead never turns into "not met".

Measurement conventions (fixed a priori; they are ours, not published thresholds):
  - Median beat of a 0.05-150 Hz signal (the AHA 2007 Part I diagnostic bandwidth), each beat first referred to its
    own PR-segment level (mean of 20 to 6 ms before QRS onset), so ST deviation is measured against the PR baseline.
  - QRS onset/offset: the learned delineation's global boundaries when the QRS duration came from it, else the
    classical spatial-velocity boundaries (the same method and threshold as measure.measure()).
  - A wave is a run of one sign inside the QRS with |peak| >= 30 uV and >= 6 ms; smaller runs are ignored and runs of
    the same sign either side of them merge (a notch). An initial or terminal run whose extreme sits at the QRS edge
    (within 4 ms) is a baseline or ST shift, not a wave.
  - ST deviation at J+60 ms (J = QRS offset). Horizontal or downsloping ST depression: the ST level at J+60 ms is
    not more than 25 uV above the level at J (a tolerance for measurement noise).

PTB-XL mapping: each rule lists the PTB-XL statements it corresponds to; agreement() compares the rule verdict per
statement with the model's call (validation: kaggle/job_criteria.py, results/criteria_validation.json).
"""
from __future__ import annotations

import math

import numpy as np

from .measure import LEADS

MET, NOT_MET, NA = "met", "not_met", "not_measurable"
VERSION = "1"

FS = 500
MIN_WAVE_MV = 0.03
MIN_WAVE_MS = 6.0
EDGE_MS = 4.0
BASELINE_MS = (-20.0, -6.0)
ST_MS = 60.0
HORIZONTAL_TOL_MV = 0.025
BLOCKING = ("flat line (lead off?)", "clipped", "very noisy", "missing samples", "implausible amplitude")

LIMB = ("I", "II", "III", "aVR", "aVL", "aVF")
CHEST = ("V1", "V2", "V3", "V4", "V5", "V6")

# Contiguous lead pairs per territory (4th UDMI: lead groups I/aVL, II/III/aVF and V1-V6; in the chest leads only
# neighbours are contiguous). V4-V5 crosses the anterior/lateral boundary and belongs to neither territory here.
TERRITORIES = {
    "inferior": (("II", "III"), ("III", "aVF"), ("II", "aVF")),
    "anterior": (("V1", "V2"), ("V2", "V3"), ("V3", "V4")),
    "lateral": (("I", "aVL"), ("V5", "V6")),
}
# Q waves (4th UDMI): V2-V3 any Q > 20 ms or QS; I, II, aVL, aVF, V4-V6 Q >= 30 ms and >= 0.1 mV deep, or QS.
# Q waves in III, aVR and V1 do not count on their own.
Q_LEADS_V23 = ("V2", "V3")
Q_LEADS_GENERAL = ("I", "II", "aVL", "aVF", "V4", "V5", "V6")

SRC_P3 = "AHA/ACCF/HRS 2009, Part III (intraventricular conduction disturbances), Surawicz et al."
SRC_P4 = "AHA/ACCF/HRS 2009, Part IV (ST segment, T and U waves, and the QT interval), Rautaharju et al."
SRC_P5 = "AHA/ACCF/HRS 2009, Part V (chamber hypertrophy), Hancock et al."
SRC_UDMI = "Fourth Universal Definition of Myocardial Infarction (Thygesen et al., 2018)"
SRC_P6 = "AHA/ACCF/HRS 2009, Part VI (acute ischemia/infarction), Wagner et al."

# rule -> PTB-XL statements it corresponds to ("axis:" entries are PTB-XL's heart_axis column, not statements)
RULE_STATEMENTS: dict[str, tuple[str, ...]] = {
    "complete_rbbb": ("CRBBB",),
    "incomplete_rbbb": ("IRBBB",),
    "complete_lbbb": ("CLBBB",),
    "incomplete_lbbb": ("ILBBB",),
    "ivcd": ("IVCD",),
    "lafb": ("LAFB",),
    "lpfb": ("LPFB",),
    "left_axis_deviation": ("axis:LAD", "axis:ALAD"),
    "right_axis_deviation": ("axis:RAD", "axis:ARAD"),
    "lvh_sokolow_lyon": ("LVH", "VCLVH"),
    "lvh_cornell": ("LVH", "VCLVH"),
    "lvh_voltage": ("LVH", "VCLVH"),
    "rvh": ("RVH",),
    "low_voltage_limb": ("LVOLT",),
    "low_voltage_chest": ("LVOLT",),
    "short_pr": (),
    "first_degree_av_block": ("1AVB", "LPR"),
    "long_qtc": ("LNGQT",),
    "q_waves_inferior": ("IMI", "ILMI", "IPMI", "IPLMI"),
    "q_waves_anterior": ("AMI", "ASMI", "ALMI"),
    "q_waves_lateral": ("LMI", "ALMI", "ILMI", "IPLMI"),
    "q_waves_any": ("QWAVE", "IMI", "ILMI", "IPMI", "IPLMI", "AMI", "ASMI", "ALMI", "LMI"),
    "st_elevation_inferior": ("INJIN", "INJIL"),
    "st_elevation_anterior": ("INJAS", "INJAL"),
    "st_elevation_lateral": ("INJLA", "INJAL", "INJIL"),
    "st_elevation_any": ("STE_", "INJAS", "INJAL", "INJIN", "INJIL", "INJLA"),
    "st_depression_inferior": ("ISCIN", "ISCIL"),
    "st_depression_anterior": ("ISCAS", "ISCAN", "ISCAL"),
    "st_depression_lateral": ("ISCLA", "ISCAL", "ISCIL"),
    "st_depression_any": ("STD_", "ISC_", "ISCAS", "ISCAN", "ISCAL", "ISCIN", "ISCIL", "ISCLA"),
}

# PTB-XL statement -> the rules whose verdict stands for it (met if any is met; the most specific rules only)
STATEMENT_RULES: dict[str, tuple[str, ...]] = {
    "CRBBB": ("complete_rbbb",), "IRBBB": ("incomplete_rbbb",), "CLBBB": ("complete_lbbb",),
    "ILBBB": ("incomplete_lbbb",), "IVCD": ("ivcd",), "LAFB": ("lafb",), "LPFB": ("lpfb",),
    "LVH": ("lvh_voltage",), "VCLVH": ("lvh_voltage",), "RVH": ("rvh",), "LVOLT": ("low_voltage_limb",),
    "1AVB": ("first_degree_av_block",), "LPR": ("first_degree_av_block",), "LNGQT": ("long_qtc",),
    "QWAVE": ("q_waves_any",),
    "IMI": ("q_waves_inferior",), "IPMI": ("q_waves_inferior",),
    "ILMI": ("q_waves_inferior", "q_waves_lateral"), "IPLMI": ("q_waves_inferior", "q_waves_lateral"),
    "AMI": ("q_waves_anterior",), "ASMI": ("q_waves_anterior",), "ALMI": ("q_waves_anterior", "q_waves_lateral"),
    "LMI": ("q_waves_lateral",),
    "STE_": ("st_elevation_any",), "INJIN": ("st_elevation_inferior",), "INJAS": ("st_elevation_anterior",),
    "INJLA": ("st_elevation_lateral",), "INJAL": ("st_elevation_anterior", "st_elevation_lateral"),
    "INJIL": ("st_elevation_inferior", "st_elevation_lateral"),
    "STD_": ("st_depression_any",), "ISC_": ("st_depression_any",), "ISCIN": ("st_depression_inferior",),
    "ISCAS": ("st_depression_anterior",), "ISCAN": ("st_depression_anterior",), "ISCLA": ("st_depression_lateral",),
    "ISCAL": ("st_depression_anterior", "st_depression_lateral"),
    "ISCIL": ("st_depression_inferior", "st_depression_lateral"),
}


# ------------------------------------------------------------------------------------------------ three-valued logic
def _b(x):
    return None if x is None else bool(x)


def t_and(*xs):
    """Kleene AND over True / False / None (None = not measurable)."""
    xs = [_b(x) for x in xs]
    if any(x is False for x in xs):
        return False
    return True if all(x is True for x in xs) else None


def t_or(*xs):
    xs = [_b(x) for x in xs]
    if any(x is True for x in xs):
        return True
    return False if all(x is False for x in xs) else None


def t_not(x):
    return None if x is None else (not bool(x))


def t_cmp(value, op: str, thr: float):
    if value is None or not math.isfinite(value):
        return None
    return bool({">": value > thr, ">=": value >= thr, "<": value < thr, "<=": value <= thr}[op])


def t_any_threshold(value, op: str, thresholds) -> bool | None:
    """Compare against every threshold still possible (e.g. both sexes when sex is unknown): an answer only when they
    all agree."""
    res = {t_cmp(value, op, t) for t in thresholds}
    return res.pop() if len(res) == 1 else None


def status(x) -> str:
    x = _b(x)
    return MET if x is True else NOT_MET if x is False else NA


def _sex(sex) -> str | None:
    s = (str(sex).strip().lower()[:1] if sex is not None else "")
    return s if s in ("m", "f") else None


def _num(v):
    return float(v) if isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v)) else None


# ---------------------------------------------------------------------------------------------- per-lead morphology
def _runs(seg: np.ndarray, fs: float) -> list[dict]:
    """Waves inside the QRS: runs of one sign, small ones dropped, same-sign neighbours merged, edge shifts dropped."""
    n = len(seg)
    sgn = np.sign(seg)
    for i in range(1, n):  # exact zeros continue the previous sign
        if sgn[i] == 0:
            sgn[i] = sgn[i - 1]
    edges = np.flatnonzero(np.diff(sgn)) + 1
    bounds = list(zip(np.r_[0, edges], np.r_[edges, n]))
    min_len = MIN_WAVE_MS * fs / 1000.0
    waves = []
    for a, b in bounds:
        s = int(sgn[a])
        if s == 0:
            continue
        k = a + int(np.argmax(np.abs(seg[a:b])))
        amp = float(abs(seg[k]))
        if amp < MIN_WAVE_MV or (b - a) < min_len:
            continue
        if waves and waves[-1]["sign"] == s:  # a notch that did not count as a wave: one wave
            w = waves[-1]
            w["end"] = b
            if amp > w["amp"]:
                w["amp"], w["peak"] = amp, k
        else:
            waves.append({"sign": s, "start": a, "end": b, "amp": amp, "peak": k})
    edge = EDGE_MS * fs / 1000.0
    if waves and waves[0]["peak"] < edge:
        waves = waves[1:]
    if waves and waves[-1]["peak"] > n - 1 - edge:
        waves = waves[:-1]
    for w in waves:
        w["ms"] = (w["end"] - w["start"]) * 1000.0 / fs
    return waves


def lead_morphology(y: np.ndarray, on: int, off: int, fs: float = FS, rr_s: float | None = None) -> dict:
    """y: one lead of the baseline-corrected median beat (mV, PR baseline = 0); on/off: QRS boundaries (samples)."""
    seg = np.asarray(y[on:off + 1], float)
    waves = _runs(seg, fs)
    ms = lambda samples: samples * 1000.0 / fs
    pos = [i for i, w in enumerate(waves) if w["sign"] > 0]
    out = {"q_mv": 0.0, "q_ms": 0.0, "qs": False, "r_mv": 0.0, "r_ms": 0.0, "s_mv": 0.0, "s_ms": 0.0,
           "r_prime_mv": 0.0, "r_prime": False, "r_peak_time_ms": None, "terminal_s_ms": 0.0,
           "pattern": "", "n_waves": len(waves)}
    if not waves:
        out["pattern"] = "flat"
    elif not pos:  # no positive wave at all: a QS complex
        neg = waves
        out.update(qs=True, q_mv=max(w["amp"] for w in neg), q_ms=ms(neg[-1]["end"] - neg[0]["start"]),
                   s_mv=max(w["amp"] for w in neg), pattern="QS")
    else:
        i_r = pos[0]
        if i_r > 0:  # a negative wave before the first R
            out.update(q_mv=waves[0]["amp"], q_ms=waves[0]["ms"])
        r = waves[i_r]
        out.update(r_mv=r["amp"], r_ms=r["ms"])
        after = waves[i_r + 1:]
        negs = [w for w in after if w["sign"] < 0]
        if negs:
            out.update(s_mv=max(w["amp"] for w in negs), s_ms=negs[0]["ms"], terminal_s_ms=negs[-1]["ms"])
        rp = [w for k, w in enumerate(after) if w["sign"] > 0 and any(x["sign"] < 0 for x in after[:k])]
        if rp:
            out.update(r_prime=True, r_prime_mv=max(w["amp"] for w in rp))
        last_pos = [w for w in waves if w["sign"] > 0][-1]
        out["r_peak_time_ms"] = ms(last_pos["peak"])
        # pattern letters: capital when the wave is at least half the largest one (the usual convention)
        big = max(w["amp"] for w in waves)
        letters, seen_r, seen_s = [], 0, 0
        for k, w in enumerate(waves):
            if w["sign"] > 0:
                ch = "R" + ("'" * seen_r)
                seen_r += 1
            elif k < i_r:
                ch = "Q"
            else:
                ch = "S" + ("'" * seen_s)
                seen_s += 1
            letters.append(ch if w["amp"] >= 0.5 * big else ch.lower())
        out["pattern"] = "".join(letters)
    out["r_max_mv"] = max(out["r_mv"], out["r_prime_mv"])
    out["qrs_p2p_mv"] = float(seg.max() - seg.min()) if len(seg) else None
    st = lambda t_ms: float(y[off + int(round(t_ms * fs / 1000.0))]) if off + int(round(t_ms * fs / 1000.0)) < len(y) else None
    out["st_j_mv"] = float(y[off])
    out["st60_mv"] = st(ST_MS)
    # T amplitude: the larger extreme from J+80 ms to J + 60% of RR (at most 450 ms)
    t_end = off + int(round(min(0.45, 0.6 * (rr_s or 1.0)) * fs))
    t_seg = y[off + int(0.08 * fs): min(len(y), t_end)]
    out["t_mv"] = (float(t_seg[np.argmax(np.abs(t_seg))]) if len(t_seg) else None)
    py = lambda v: (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                    bool(v) if isinstance(v, np.bool_) else int(v) if isinstance(v, np.integer) else v)
    return {k: py(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------- the median beat
def _classical_qrs(beat: np.ndarray, r0: int, fs: int = FS) -> tuple[int, int] | None:
    """measure.measure()'s QRS boundaries (spatial velocity, its tuned threshold) on a median beat."""
    from .measure import DEFAULT_PARAMS

    sub = beat[r0 - int(0.35 * fs):]  # measure() starts its median beat 0.35 s before R
    r_sub = int(0.35 * fs)
    v = np.abs(np.diff(sub, axis=0)).sum(axis=1)
    w = max(1, int(0.008 * fs))
    v = np.convolve(v, np.ones(w) / w, mode="same")
    base = np.median(v[: int(0.10 * fs)])
    lo, hi = r_sub - int(0.12 * fs), r_sub + int(0.16 * fs)
    peak = v[lo:hi].max()
    thr = base + DEFAULT_PARAMS["qrs_thr"] * (peak - base)
    above = np.where(v[lo:hi] > thr)[0]
    if not len(above):
        return None
    off0 = r0 - r_sub
    return off0 + lo + int(above[0]), off0 + lo + int(above[-1]) + 1


def morphology_beat(sig: np.ndarray, fs: float) -> dict:
    """The served median beat (delineation/beat.py: same R peaks) plus a 0.05-150 Hz beat for amplitudes."""
    from scipy.signal import butter, filtfilt

    from .delineation.beat import PRE, POST, prepare, to_fs

    prep = prepare(sig, fs)
    if not prep["ok"]:
        return {"ok": False, "reason": prep["reason"]}
    raw = np.nan_to_num(to_fs(sig, fs))
    b, a = butter(2, [0.05, 150.0], btype="bandpass", fs=FS)
    x = filtfilt(b, a, raw, axis=0)
    r = prep["r"]
    keep = r[(r - PRE >= 0) & (r + POST <= len(x))]
    beats = np.stack([x[k - PRE: k + POST] for k in keep])  # [beats, time, leads]
    return {"ok": True, "prep": prep, "beats": beats, "r0": PRE}


def _boundaries(measurements: dict, mb: dict) -> tuple[int, int, str] | None:
    d = (measurements or {}).get("delineation") or {}
    learned = (d.get("source") or {}).get("qrs_ms") == "learned"
    bms = d.get("boundaries_ms_from_r") or {}
    r0 = mb["r0"]
    if learned and _num(bms.get("qrs_on")) is not None and _num(bms.get("qrs_off")) is not None:
        on = r0 + int(round(bms["qrs_on"] * FS / 1000.0))
        off = r0 + int(round(bms["qrs_off"] * FS / 1000.0))
        if off > on:
            return on, off, "learned"
    cl = _classical_qrs(mb["prep"]["beat"], r0)
    return (cl[0], cl[1], "classical") if cl and cl[1] > cl[0] else None


def usable_leads(sig: np.ndarray, quality: dict | None) -> dict[str, str | None]:
    """Per lead: None if its morphology can be read, else why not."""
    out = {}
    probs = (quality or {}).get("problems") or {}
    for j, name in enumerate(LEADS):
        x = np.asarray(sig[:, j], float)
        if not np.isfinite(x).any():
            out[name] = "not recorded"
        elif not np.isfinite(x).all():
            out[name] = "only partly recorded"
        elif any(i in BLOCKING for i in probs.get(name, [])):
            out[name] = "quality: " + ", ".join(i for i in probs[name] if i in BLOCKING)
        else:
            out[name] = None
    return out


def referenced_beat(sig: np.ndarray, fs: float, measurements: dict) -> dict:
    """The median beat the morphology is read on: 0.05-150 Hz, 500 Hz, every beat referred to its own PR-segment level.

    {"ok", "beat" [LENGTH, 12] mV, "r0" (R, samples), "on", "off" (QRS boundaries, samples), "source", "rr_s",
    "n_beats"} or {"ok": False, "reason"}."""
    if fs < 250:
        return {"ok": False, "reason": f"sampled at {fs:g} Hz; wave amplitudes and durations need >= 250 Hz"}
    if not (measurements or {}).get("ok"):
        return {"ok": False, "reason": (measurements or {}).get("reason") or "no measurements"}
    if "qrs_ms" in ((measurements or {}).get("check") or []):  # the boundaries themselves look wrong
        return {"ok": False, "reason": "the QRS boundaries were implausible (QRS duration marked 'check')"}
    mb = morphology_beat(sig, fs)
    if not mb["ok"]:
        return {"ok": False, "reason": mb["reason"]}
    bnd = _boundaries(measurements, mb)
    if bnd is None:
        return {"ok": False, "reason": "QRS boundaries not found"}
    on, off, src = bnd
    lo, hi = on + int(BASELINE_MS[0] * FS / 1000.0), on + int(BASELINE_MS[1] * FS / 1000.0)
    beats = mb["beats"] - mb["beats"][:, lo:hi + 1, :].mean(axis=1, keepdims=True)
    return {"ok": True, "beat": np.median(beats, axis=0), "r0": mb["r0"], "on": on, "off": off, "source": src,
            "rr_s": mb["prep"]["rr_s"], "n_beats": int(len(mb["beats"]))}


def morphology(sig: np.ndarray, fs: float, measurements: dict, quality: dict | None = None) -> dict:
    """Per-lead morphology on the median beat. {"ok", "leads": {lead: {...} or None}, "unusable": {lead: why},
    "qrs_boundaries": {...}} or {"ok": False, "reason"}."""
    b = referenced_beat(sig, fs, measurements)
    return b if not b["ok"] else beat_morphology(b, usable_leads(sig, quality))


def beat_morphology(b: dict, why: dict[str, str | None]) -> dict:
    """morphology() of an already built referenced_beat(); why: usable_leads()."""
    on, off = b["on"], b["off"]
    leads = {name: (lead_morphology(b["beat"][:, j], on, off, FS, b["rr_s"]) if why[name] is None else None)
             for j, name in enumerate(LEADS)}
    ms = lambda s: (s - b["r0"]) * 1000.0 / FS
    return {"ok": True, "leads": leads, "unusable": {k: v for k, v in why.items() if v},
            "qrs_boundaries": {"source": b["source"], "qrs_on_ms_from_r": ms(on), "qrs_off_ms_from_r": ms(off)},
            "n_beats": b["n_beats"]}


# ------------------------------------------------------------------------------------------------------ the rules
class _Ctx:
    def __init__(self, morph: dict, measurements: dict, sex, age):
        self.m = measurements or {}
        self.ok = bool(morph.get("ok"))
        self.leads = morph.get("leads") or {}
        self.unusable = morph.get("unusable") or {}
        self.reason = morph.get("reason")
        self.sex = _sex(sex)
        self.age = _num(age)
        check = set(self.m.get("check") or [])  # values outside plausible ranges: measurement failures, not findings
        val = lambda k: _num(self.m.get(k)) if self.m.get("ok") and k not in check else None
        self.qrs = val("qrs_ms")
        self.axis = val("qrs_axis_deg") if "qrs_ms" not in check else None
        self.pr = val("pr_ms")
        self.qtc = val("qtc_bazett_ms") if not ({"qrs_ms", "heart_rate_bpm"} & check) else None
        self.check = check

    def L(self, lead: str) -> dict | None:
        return self.leads.get(lead) if self.ok else None

    def v(self, lead: str, key: str):
        d = self.L(lead)
        return None if d is None else d.get(key)

    def missing(self, leads) -> list[str]:
        return [l for l in leads if self.L(l) is None]


def _why_na(ctx: _Ctx, leads=(), needs=()) -> str:
    if not ctx.ok and leads:
        return ctx.reason or "morphology not available"
    parts = []
    miss = ctx.missing(leads)
    if miss:
        parts.append("leads not measurable: " + ", ".join(f"{l} ({ctx.unusable.get(l, 'unavailable')})" for l in miss))
    for n in needs:
        parts.append(n)
    return "; ".join(parts) or "a value it depends on could not be measured"


def _rule(rule: str, name: str, x, values: dict, source: str, leads=(), needs=(), ctx: _Ctx | None = None) -> dict:
    out = {"rule": rule, "name": name, "status": status(x), "values": values, "source": source,
           "statements": list(RULE_STATEMENTS.get(rule, ()))}
    if x is None and ctx is not None:
        out["reason"] = _why_na(ctx, leads, needs)
    return out


def _round(d: dict) -> dict:
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


def _rbbb_parts(ctx: _Ctx):
    """Criteria 2-4 of complete RBBB (AHA/ACCF/HRS 2009 Part III), shared by the incomplete form."""
    def v1v2_rsr(lead):
        d = ctx.L(lead)
        return None if d is None else bool(d["r_prime"])

    def pure_r_v1():  # dominant R in V1 (no S deeper than R, no R'), with R-peak time > 50 ms
        d = ctx.L("V1")
        if d is None:
            return None
        dominant = d["r_mv"] > 0 and not d["r_prime"] and d["s_mv"] < d["r_mv"] and d["q_mv"] == 0
        return dominant and (d["r_peak_time_ms"] or 0) > 50

    def wide_s(lead):  # S longer than R, or longer than 40 ms
        d = ctx.L(lead)
        if d is None:
            return None
        s = d["terminal_s_ms"]
        return s > 0 and (s > d["r_ms"] or s > 40)

    c2 = t_or(v1v2_rsr("V1"), v1v2_rsr("V2"), pure_r_v1())
    c3 = t_and(wide_s("I"), wide_s("V6"))
    vals = {"rsr_prime_V1": v1v2_rsr("V1"), "rsr_prime_V2": v1v2_rsr("V2"),
            "pattern_V1": ctx.v("V1", "pattern"), "r_peak_time_V1_ms": ctx.v("V1", "r_peak_time_ms"),
            "terminal_s_I_ms": ctx.v("I", "terminal_s_ms"), "r_I_ms": ctx.v("I", "r_ms"),
            "terminal_s_V6_ms": ctx.v("V6", "terminal_s_ms"), "r_V6_ms": ctx.v("V6", "r_ms")}
    return c2, c3, vals


def _lbbb_q_absent(ctx: _Ctx, leads=("I", "V5", "V6")):
    return t_and(*[(None if ctx.L(l) is None else (ctx.v(l, "q_mv") == 0 and not ctx.v(l, "qs"))) for l in leads])


def _rpt_over(ctx: _Ctx, leads, ms: float):
    return t_and(*[t_cmp(ctx.v(l, "r_peak_time_ms"), ">", ms) for l in leads])


def _lvh(ctx: _Ctx):
    s_v1, r_v5, r_v6 = ctx.v("V1", "s_mv"), ctx.v("V5", "r_max_mv"), ctx.v("V6", "r_max_mv")
    r_avl, s_v3 = ctx.v("aVL", "r_max_mv"), ctx.v("V3", "s_mv")
    sok_sum = (s_v1 + max(r_v5, r_v6)) if None not in (s_v1, r_v5, r_v6) else None
    if sok_sum is None and s_v1 is not None and (r_v5 is not None or r_v6 is not None):
        part = s_v1 + (r_v5 if r_v5 is not None else r_v6)
        sok_sum_partial = part  # a lower bound when one of V5/V6 is missing
    else:
        sok_sum_partial = None
    sok_chest = t_cmp(sok_sum, ">", 3.5)
    if sok_chest is None and sok_sum_partial is not None and sok_sum_partial > 3.5:
        sok_chest = True
    sok = t_or(sok_chest, t_cmp(r_avl, ">", 1.1))
    cornell_sum = (r_avl + s_v3) if None not in (r_avl, s_v3) else None
    thr = {"m": (2.8,), "f": (2.0,)}.get(ctx.sex, (2.8, 2.0))
    cornell = t_any_threshold(cornell_sum, ">", thr)
    return sok, cornell, {"S_V1_mv": s_v1, "R_V5_mv": r_v5, "R_V6_mv": r_v6, "R_aVL_mv": r_avl, "S_V3_mv": s_v3,
                          "sokolow_lyon_sum_mv": sok_sum, "cornell_sum_mv": cornell_sum,
                          "cornell_threshold_mv": thr[0] if len(thr) == 1 else None, "sex": ctx.sex}


def _q_lead(ctx: _Ctx, lead: str):
    d = ctx.L(lead)
    if d is None:
        return None
    if lead not in Q_LEADS_V23 + Q_LEADS_GENERAL:
        return False  # III, aVR, V1: never on their own
    if d["qs"]:
        return True
    if lead in Q_LEADS_V23:
        return d["q_ms"] > 20
    return d["q_ms"] >= 30 and d["q_mv"] >= 0.1


def _ste_thresholds(ctx: _Ctx, lead: str) -> tuple[float, ...]:
    if lead not in ("V2", "V3"):
        return (0.1,)
    if ctx.sex == "f":
        return (0.15,)
    men = (0.2,) if (ctx.age is not None and ctx.age >= 40) else (0.25,) if ctx.age is not None else (0.2, 0.25)
    return men if ctx.sex == "m" else (0.15, *men)


def _ste_lead(ctx: _Ctx, lead: str):
    return t_any_threshold(ctx.v(lead, "st60_mv"), ">=", _ste_thresholds(ctx, lead))


def _std_lead(ctx: _Ctx, lead: str):
    st60, stj = ctx.v(lead, "st60_mv"), ctx.v(lead, "st_j_mv")
    if st60 is None or stj is None:
        return None
    return st60 <= -0.05 and (st60 - stj) <= HORIZONTAL_TOL_MV


def _territory(ctx: _Ctx, territory: str, per_lead) -> tuple[object, list[str], list[list[str]]]:
    pairs = TERRITORIES[territory]
    leads = sorted({l for p in pairs for l in p}, key=LEADS.index)
    lv = {l: per_lead(ctx, l) for l in leads}
    x = t_or(*[t_and(lv[a], lv[b]) for a, b in pairs])
    return x, [l for l in leads if lv[l] is True], [[a, b] for a, b in pairs if lv[a] is True and lv[b] is True]


def evaluate(morph: dict, measurements: dict, sex=None, age=None) -> list[dict]:
    """All rules, in a fixed order. morph: morphology() output; measurements: measure()/measure_learned() output."""
    ctx = _Ctx(morph, measurements, sex, age)
    qrs, axis, pr = ctx.qrs, ctx.axis, ctx.pr
    out = []
    qrs_na = [] if qrs is not None else ["QRS duration not measured" + (" reliably (marked 'check')" if "qrs_ms" in ctx.check
                                                                         else "")]
    axis_na = [] if axis is not None else ["frontal QRS axis not measured (needs leads I and aVF)"]

    # --- right bundle branch block
    c2, c3, rv = _rbbb_parts(ctx)
    rb_leads = ("V1", "V2", "I", "V6")
    crbbb = t_and(t_cmp(qrs, ">=", 120), c2, c3)
    out.append(_rule("complete_rbbb", "Complete right bundle branch block", crbbb,
                     _round({"qrs_ms": qrs, **rv}),
                     SRC_P3 + ": QRS >= 120 ms; rsr', rsR' or rSR' in V1 or V2 (or a dominant R in V1 with R-peak "
                     "time > 50 ms); S wave longer than R or > 40 ms in I and V6", rb_leads, qrs_na, ctx))
    irbbb = t_and(t_cmp(qrs, ">=", 110), t_cmp(qrs, "<", 120), c2, c3)
    out.append(_rule("incomplete_rbbb", "Incomplete right bundle branch block", irbbb, _round({"qrs_ms": qrs, **rv}),
                     SRC_P3 + ": QRS 110-119 ms with the other criteria of complete RBBB", rb_leads, qrs_na, ctx))
    rbbb_any = t_or(crbbb, irbbb)

    # --- left bundle branch block
    dom = lambda l: None if ctx.L(l) is None else ctx.v(l, "r_max_mv") > ctx.v(l, "s_mv")
    lb_leads = ("I", "aVL", "V5", "V6")
    broad_r = t_and(dom("I"), dom("aVL"))
    q_abs = _lbbb_q_absent(ctx)

    def lateral(l):  # R-peak time > 60 ms, unless the lead shows the RS of a displaced transition (criterion 2)
        d = ctx.L(l)
        if d is None:
            return None, None
        rpt = t_cmp(d["r_peak_time_ms"], ">", 60) if d["r_peak_time_ms"] is not None else False
        rs = d["r_mv"] > 0 and d["s_mv"] >= d["r_max_mv"]
        return t_or(rpt, rs), rpt
    (ok5, rpt5), (ok6, rpt6) = lateral("V5"), lateral("V6")
    rpt56 = t_and(ok5, ok6, t_or(rpt5, rpt6))
    lv = {"qrs_ms": qrs, "dominant_r_I": dom("I"), "dominant_r_aVL": dom("aVL"), "no_q_I_V5_V6": q_abs,
          "pattern_I": ctx.v("I", "pattern"), "pattern_aVL": ctx.v("aVL", "pattern"),
          "pattern_V5": ctx.v("V5", "pattern"), "pattern_V6": ctx.v("V6", "pattern"),
          "r_peak_time_V5_ms": ctx.v("V5", "r_peak_time_ms"), "r_peak_time_V6_ms": ctx.v("V6", "r_peak_time_ms")}
    clbbb = t_and(t_cmp(qrs, ">=", 120), broad_r, q_abs, rpt56)
    out.append(_rule("complete_lbbb", "Complete left bundle branch block", clbbb, _round(lv),
                     SRC_P3 + ": QRS >= 120 ms; broad R in I and aVL (R larger than S); no q in I, V5 and V6; "
                     "R-peak time > 60 ms in V5 and V6 (a lead with the RS pattern of a displaced transition, which "
                     "the guideline allows in V5-V6, is exempt; at least one of V5, V6 must show it)", lb_leads,
                     qrs_na, ctx))
    sok, cornell, lvh_vals = _lvh(ctx)
    lvh_any = t_or(sok, cornell)
    rpt456 = _rpt_over(ctx, ("V4", "V5", "V6"), 60)
    ilbbb = t_and(t_cmp(qrs, ">=", 110), t_cmp(qrs, "<", 120), lvh_any, rpt456, q_abs)
    out.append(_rule("incomplete_lbbb", "Incomplete left bundle branch block", ilbbb,
                     _round({"qrs_ms": qrs, "lvh_voltage": lvh_any, "no_q_I_V5_V6": q_abs,
                             "r_peak_time_V4_ms": ctx.v("V4", "r_peak_time_ms"),
                             "r_peak_time_V5_ms": ctx.v("V5", "r_peak_time_ms"),
                             "r_peak_time_V6_ms": ctx.v("V6", "r_peak_time_ms")}),
                     SRC_P3 + ": QRS 110-119 ms; LVH pattern; R-peak time > 60 ms in V4, V5 and V6; no q in I, V5 "
                     "and V6", ("I", "V1", "V3", "V4", "V5", "V6", "aVL"), qrs_na, ctx))
    lbbb_any = t_or(clbbb, ilbbb)

    # --- non-specific intraventricular conduction delay
    ivcd = t_and(t_cmp(qrs, ">", 110), t_not(rbbb_any), t_not(lbbb_any))
    out.append(_rule("ivcd", "Non-specific intraventricular conduction delay", ivcd,
                     _round({"qrs_ms": qrs, "rbbb_criteria": rbbb_any, "lbbb_criteria": lbbb_any}),
                     SRC_P3 + ": QRS > 110 ms without the criteria of right or left bundle branch block",
                     ("I", "V1", "V2", "V5", "V6"), qrs_na, ctx))

    # --- fascicular blocks
    def pat(lead, kind):
        d = ctx.L(lead)
        if d is None:
            return None
        if kind == "qR":  # small initial q, then a dominant R
            return d["q_mv"] > 0 and not d["qs"] and d["r_max_mv"] > d["q_mv"] and d["r_max_mv"] > d["s_mv"]
        return d["q_mv"] == 0 and d["r_mv"] > 0 and d["s_mv"] > d["r_max_mv"]  # rS
    lafb = t_and(t_cmp(axis, "<=", -45), t_cmp(axis, ">=", -90), pat("aVL", "qR"),
                 t_cmp(ctx.v("aVL", "r_peak_time_ms"), ">=", 45), pat("II", "rS"), pat("III", "rS"), pat("aVF", "rS"),
                 t_cmp(qrs, "<", 120))
    out.append(_rule("lafb", "Left anterior fascicular block", lafb,
                     _round({"qrs_axis_deg": axis, "qrs_ms": qrs, "pattern_aVL": ctx.v("aVL", "pattern"),
                             "r_peak_time_aVL_ms": ctx.v("aVL", "r_peak_time_ms"), "pattern_II": ctx.v("II", "pattern"),
                             "pattern_III": ctx.v("III", "pattern"), "pattern_aVF": ctx.v("aVF", "pattern")}),
                     SRC_P3 + ": axis -45 to -90 degrees; qR in aVL; R-peak time in aVL >= 45 ms; rS in II, III and "
                     "aVF; QRS < 120 ms", ("aVL", "II", "III", "aVF"), qrs_na + axis_na, ctx))
    lpfb = t_and(t_cmp(axis, ">=", 90), t_cmp(axis, "<=", 180), pat("I", "rS"), pat("aVL", "rS"), pat("III", "qR"),
                 pat("aVF", "qR"), t_cmp(qrs, "<", 120))
    out.append(_rule("lpfb", "Left posterior fascicular block", lpfb,
                     _round({"qrs_axis_deg": axis, "qrs_ms": qrs, "pattern_I": ctx.v("I", "pattern"),
                             "pattern_aVL": ctx.v("aVL", "pattern"), "pattern_III": ctx.v("III", "pattern"),
                             "pattern_aVF": ctx.v("aVF", "pattern")}),
                     SRC_P3 + ": axis 90 to 180 degrees; rS in I and aVL; qR in III and aVF; QRS < 120 ms (other "
                     "causes of right axis deviation excluded clinically)", ("I", "aVL", "III", "aVF"),
                     qrs_na + axis_na, ctx))

    # --- axis
    lad = t_and(t_cmp(axis, "<=", -30), t_cmp(axis, ">=", -90))
    out.append(_rule("left_axis_deviation", "Left axis deviation", lad, _round({"qrs_axis_deg": axis}),
                     SRC_P3 + ": frontal QRS axis -30 to -90 degrees", (), axis_na, ctx))
    rad = t_and(t_cmp(axis, ">=", 90), t_cmp(axis, "<=", 180))
    out.append(_rule("right_axis_deviation", "Right axis deviation", rad, _round({"qrs_axis_deg": axis}),
                     SRC_P3 + ": frontal QRS axis 90 to 180 degrees", (), axis_na, ctx))

    # --- hypertrophy
    out.append(_rule("lvh_sokolow_lyon", "Left ventricular hypertrophy (Sokolow-Lyon voltage)", sok, _round(lvh_vals),
                     SRC_P5 + ": S in V1 + R in V5 or V6 > 3.5 mV, or R in aVL > 1.1 mV (Sokolow and Lyon, 1949)",
                     ("V1", "V5", "V6", "aVL"), (), ctx))
    out.append(_rule("lvh_cornell", "Left ventricular hypertrophy (Cornell voltage)", cornell, _round(lvh_vals),
                     SRC_P5 + ": R in aVL + S in V3 > 2.8 mV in men, > 2.0 mV in women (Casale et al., 1985)",
                     ("aVL", "V3"), [] if ctx.sex else ["sex unknown and the sum lies between the two thresholds"], ctx))
    out.append(_rule("lvh_voltage", "Left ventricular hypertrophy (voltage, either criterion)", lvh_any,
                     _round({**lvh_vals, "sokolow_lyon": sok, "cornell": cornell}),
                     SRC_P5 + ": Sokolow-Lyon or Cornell voltage (voltage alone; the guideline asks for more than "
                     "voltage to call hypertrophy)", ("V1", "V3", "V5", "V6", "aVL"), (), ctx))
    r1, s1 = ctx.v("V1", "r_max_mv"), ctx.v("V1", "s_mv")
    rs_v1 = None if r1 is None else (r1 > s1 if r1 > 0 else False)
    rvh = t_and(rs_v1, rad, t_cmp(qrs, "<", 120))
    out.append(_rule("rvh", "Right ventricular hypertrophy", rvh,
                     _round({"R_V1_mv": r1, "S_V1_mv": s1, "R_S_V1": (r1 / s1 if s1 else None) if r1 is not None else None,
                             "qrs_axis_deg": axis, "qrs_ms": qrs}),
                     SRC_P5 + ": R/S ratio in V1 > 1 with right axis deviation (not with QRS >= 120 ms, where right "
                     "bundle branch block makes V1 uninterpretable for this)", ("V1",), qrs_na + axis_na, ctx))

    # --- low voltage
    p2p = {l: ctx.v(l, "qrs_p2p_mv") for l in LEADS}
    lv_limb = t_and(*[t_cmp(p2p[l], "<", 0.5) for l in LIMB])
    out.append(_rule("low_voltage_limb", "Low QRS voltage (limb leads)", lv_limb,
                     _round({f"p2p_{l}_mv": p2p[l] for l in LIMB}),
                     "AHA/ACC/HRS 2007 Part II statement list (Mason et al.): QRS peak-to-peak < 0.5 mV in every limb "
                     "lead", LIMB, (), ctx))
    lv_chest = t_and(*[t_cmp(p2p[l], "<", 1.0) for l in CHEST])
    out.append(_rule("low_voltage_chest", "Low QRS voltage (chest leads)", lv_chest,
                     _round({f"p2p_{l}_mv": p2p[l] for l in CHEST}),
                     "AHA/ACC/HRS 2007 Part II statement list (Mason et al.): QRS peak-to-peak < 1.0 mV in every chest "
                     "lead", CHEST, (), ctx))

    # --- intervals (the measured findings' rules, kept)
    p_prob = ((measurements or {}).get("delineation") or {}).get("p_waves_probability")
    p_ok = None if p_prob is None else p_prob >= 0.5
    pr_na = [] if pr is not None else ["PR interval not measured (no P waves found)"]
    short_pr = t_and(t_cmp(pr, "<", 120), True if p_prob is None else p_ok)
    out.append(_rule("short_pr", "Short PR interval", short_pr, _round({"pr_ms": pr, "p_waves_probability": p_prob}),
                     "AHA/ACC/HRS 2007 Part II statement list (Mason et al.): PR < 120 ms with P waves present", (),
                     pr_na, ctx))
    avb = t_and(t_cmp(pr, ">", 200), True if p_prob is None else p_ok)
    out.append(_rule("first_degree_av_block", "First-degree AV block", avb,
                     _round({"pr_ms": pr, "p_waves_probability": p_prob}),
                     "AHA/ACCF/HRS 2009: PR interval > 200 ms with P waves present", (), pr_na, ctx))
    qtc = ctx.qtc
    hr = _num((measurements or {}).get("heart_rate_bpm"))
    qt_thr = {"m": (450,), "f": (460,)}.get(ctx.sex, (450, 460))
    lq = t_any_threshold(qtc, ">=", qt_thr)
    lq_vals = {"qtc_bazett_ms": qtc, "threshold_ms": qt_thr[0] if len(qt_thr) == 1 else None, "sex": ctx.sex}
    if hr is not None and hr > 100:
        lq_vals["caveat"] = "Bazett's correction over-corrects above 100 bpm"
    if qrs is not None and qrs >= 120:
        lq_vals["caveat_qrs"] = "a wide QRS lengthens the QT; the guideline suggests the JT interval then"
    out.append(_rule("long_qtc", "Prolonged QTc", lq, _round(lq_vals),
                     SRC_P4 + ": QTc (Bazett) >= 450 ms in men, >= 460 ms in women",
                     (), ([] if qtc is not None else ["QT not measured"])
                     + ([] if ctx.sex or lq is not None else ["sex unknown and QTc lies between 450 and 460 ms"]), ctx))

    # --- Q waves and ST deviation by territory (not applicable with left bundle branch block)
    confound = clbbb
    conf_na = ["complete left bundle branch block may be present, which invalidates these criteria"]
    for kind, per_lead, title, src in (
        ("q_waves", _q_lead, "Pathological Q waves",
         SRC_UDMI + ": any Q > 20 ms or QS in V2-V3; Q >= 30 ms and >= 0.1 mV deep or QS in I, II, aVL, aVF, V4-V6; "
         "in two contiguous leads; not with left bundle branch block"),
        ("st_elevation", _ste_lead, "ST elevation",
         SRC_UDMI + " / " + SRC_P6 + ": >= 0.1 mV in two contiguous leads; in V2-V3 >= 0.2 mV men >= 40 y, >= 0.25 mV "
         "men < 40 y, >= 0.15 mV women; measured at J+60 ms against the PR baseline (the definition uses the J point); "
         "not with left bundle branch block"),
        ("st_depression", _std_lead, "ST depression",
         SRC_UDMI + ": new horizontal or downsloping ST depression >= 0.05 mV in two contiguous leads; measured at "
         "J+60 ms against the PR baseline; not with left bundle branch block"),
    ):
        any_x, any_vals = [], {}
        for terr in ("inferior", "anterior", "lateral"):
            x, leads_met, pairs_met = _territory(ctx, terr, per_lead)
            terr_leads = sorted({l for p in TERRITORIES[terr] for l in p}, key=LEADS.index)
            raw = x
            if confound is True and raw is not False:
                x = None  # the criteria do not apply: not measurable rather than not met
            elif confound is None and raw is True:
                x = None
            vals = {"leads_meeting": leads_met, "contiguous_pairs_meeting": pairs_met}
            if kind == "q_waves":
                vals.update({f"q_{l}_ms": ctx.v(l, "q_ms") for l in terr_leads})
                vals.update({f"q_{l}_mv": ctx.v(l, "q_mv") for l in terr_leads})
                vals.update({f"qs_{l}": ctx.v(l, "qs") for l in terr_leads})
            else:
                vals.update({f"st60_{l}_mv": ctx.v(l, "st60_mv") for l in terr_leads})
                if kind == "st_depression":
                    vals.update({f"st_j_{l}_mv": ctx.v(l, "st_j_mv") for l in terr_leads})
                else:
                    vals.update({f"threshold_{l}_mv": (_ste_thresholds(ctx, l)[0] if len(_ste_thresholds(ctx, l)) == 1
                                                       else None) for l in terr_leads})
            needs = []
            if confound is True and x is None:
                needs = ["complete left bundle branch block: these criteria do not apply"]
            elif confound is None and raw is True:
                needs = conf_na
            elif x is None and kind == "st_elevation" and not ctx.missing(terr_leads):
                needs = ["the V2-V3 threshold depends on sex and age, which are not fully known"]
            r = _rule(f"{kind}_{terr}", f"{title}, {terr} leads", x, _round(vals), src, terr_leads, needs, ctx)
            if confound is True and x is None:
                r["reason"] = needs[0]
            out.append(r)
            any_x.append(x)
            any_vals[terr] = r["status"]
        xa = t_or(*any_x)
        ra = _rule(f"{kind}_any", f"{title}, any territory", xa, any_vals, src, (), (), ctx)
        if xa is None:
            ra["reason"] = "no territory meets the criteria and at least one could not be measured"
        out.append(ra)
    return out


# ---------------------------------------------------------------------------------------------- statements, agreement
def statement_verdicts(rules: list[dict]) -> dict[str, str]:
    by = {r["rule"]: r["status"] for r in rules}
    out = {}
    for code, names in STATEMENT_RULES.items():
        xs = [True if by.get(n) == MET else False if by.get(n) == NOT_MET else None for n in names]
        out[code] = status(t_or(*xs))
    return out


def _model_positive(s: dict) -> bool | None:
    call = s.get("call")
    if call is not None:
        return call == "likely"
    if s.get("threshold") is not None:  # no calibrated calls for this kind of recording: the best-F1 cut-off
        return bool(s.get("flagged"))
    return None


def agreement(rule_verdict: str, model_positive: bool | None) -> str | None:
    """Rules vs model for one statement: agree / model_only / rules_only / not_measurable (None: no model reading).

    The model "calls" a statement when its call is "likely" (or, without calibrated calls, when it is flagged);
    "can't tell" and "unlikely" are not calls. A not-measurable rule is "not_measurable" whatever the model says."""
    if rule_verdict == NA:
        return "not_measurable"
    if model_positive is None:
        return None
    met = rule_verdict == MET
    if met == model_positive:
        return "agree"
    return "model_only" if model_positive else "rules_only"


def statements(rules: list[dict], diagnosis: dict | None) -> list[dict]:
    """Per PTB-XL statement: the rules' verdict, the model's call and their agreement."""
    model = {s["code"]: s for s in ((diagnosis or {}).get("statements") or [])}
    out = []
    for code, verdict in statement_verdicts(rules).items():
        s = model.get(code)
        pos = _model_positive(s) if s else None
        out.append({"code": code, "rules": list(STATEMENT_RULES[code]), "rules_verdict": verdict,
                    "model_call": (s.get("call") if s else None),
                    "model_probability": (s.get("probability") if s else None),
                    "model_calls_it": pos, "agreement": agreement(verdict, pos)})
    return out


def measurement_signal(ecg) -> tuple[np.ndarray, float]:
    """The signal the API measures (api/main.py inspect()): 500 Hz when recorded at >= 250 Hz, else as recorded."""
    from .io.ecg import resample

    fs = 500.0 if ecg.fs >= 250 else float(ecg.fs)
    return (resample(ecg, fs) if fs != ecg.fs else ecg.signal), fs


def read(sig: np.ndarray, fs: float, measurements: dict, quality: dict | None = None, sex=None, age=None,
         diagnosis: dict | None = None) -> dict:
    """The whole criteria block of a reading: per-lead morphology, rule results and per-statement agreement."""
    try:
        morph = morphology(sig, fs, measurements, quality)
    except Exception as e:  # never take the reading down
        morph = {"ok": False, "reason": f"morphology failed: {type(e).__name__}"}
    rules = evaluate(morph, measurements, sex, age)
    return {
        "version": VERSION,
        "rules": rules,
        "statements": statements(rules, diagnosis),
        "morphology": {k: morph.get(k) for k in ("ok", "reason", "leads", "unusable", "qrs_boundaries", "n_beats")
                       if k in morph},
        "patient": {"sex": _sex(sex), "age": _num(age)},
        "note": ("Textbook criteria with published thresholds, applied to our measurements; shown next to the model, "
                 "never instead of it. 'not_measurable' means a lead or value it needs is missing or unreadable."),
    }
