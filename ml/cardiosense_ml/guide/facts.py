"""The reading as a compact fact sheet: what the guide may say, each piece with its placeholder and its source.

    sheet = build(reading, codes=["CRBBB"], tapped={"lead": "V2", "t_ms": 1240, "wave": "T"})
    sheet.slots   {"n1": "81 bpm", "f1": "Complete right bundle branch block", "c1": "likely", ...}
    sheet.cites   {"n1": {"kind": "reading", "field": "measurements.heart_rate_bpm", ...}, ...}
    sheet.lines   the fact lines the model sees ("n1 = 81 bpm: heart rate (usual 60-100 bpm)")
    sheet.numbers every number an answer may contain (the facts' own values, usual ranges, 112)

A reading sent by a browser is untrusted: `sanitize` keeps only known keys, known codes and finite numbers of the
right type, and every word the guide shows or the model sees comes from our own tables (statement names from the
model card, rule names and sources from criteria_rules.json, measured findings recomputed from the measurements,
notes rebuilt from the routing numbers, limitations from the served model card). Odd input never raises.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import json
from functools import lru_cache
from pathlib import Path

from . import library
from .locked import NUM

EMERGENCY_NUMBER = 112
# usual adult ranges, as the website's measurement table shows them (src/lib/cardiosense/reading.ts)
MEASUREMENTS = [
    # key, field, label (en), label (hinglish), unit, usual text, low, high
    ("heart_rate", "heart_rate_bpm", "heart rate (pulse, dhadkan)", "heart rate (dhadkan)", "bpm", "60-100 bpm", 60, 100),
    ("pr", "pr_ms", "PR interval", "PR interval", "ms", "120-200 ms", 120, 200),
    ("qrs", "qrs_ms", "QRS duration", "QRS duration", "ms", "under 120 ms", None, 120),
    ("qt", "qt_ms", "QT interval", "QT interval", "ms", "depends on heart rate", None, None),
    ("qtc_bazett", "qtc_bazett_ms", "QTc (Bazett)", "QTc (Bazett)", "ms", None, None, None),
    ("qtc_fridericia", "qtc_fridericia_ms", "QTc (Fridericia)", "QTc (Fridericia)", "ms", None, None, None),
    ("axis", "qrs_axis_deg", "QRS axis", "QRS axis", "degrees", "-30 to +90 degrees", -30, 90),
]
CALLS = ("likely", "can't tell", "unlikely")
WAVES = {
    "p": ("P wave", ["pr"]), "pr": ("PR segment", ["pr"]), "qrs": ("QRS complex", ["qrs", "axis"]),
    "st": ("ST segment", ["qt"]), "t": ("T wave", ["qt", "qtc_bazett", "qtc_fridericia"]),
    "qt": ("QT interval", ["qt", "qtc_bazett", "qtc_fridericia"]), "u": ("U wave", ["qt"]),
    "between": ("space between beats", ["heart_rate"]), "tp": ("space between beats", ["heart_rate"]),
    "noise": ("noisy part", []),
}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MAX_CANT_TELL = 5
MAX_DISAGREEMENTS = 4


def pct(p) -> str:
    """'97%', '<1%', '>99%' as the website shows probabilities (never 0% or 100%)."""
    if p is None or not math.isfinite(p):
        return "unknown"
    if p < 0.005:
        return "<1%"
    if p > 0.995:
        return ">99%"
    return f"{p * 100:.0f}%"


def _num(v, lo: float = -1e6, hi: float = 1e6):
    """A finite float within [lo, hi], or None (bools, strings, NaN, huge integers and the like are None)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) and lo <= f <= hi else None


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _l(x) -> list:
    return x if isinstance(x, list) else []


@lru_cache(maxsize=1)
def rule_table() -> dict:
    return json.loads((Path(__file__).resolve().parent / "data" / "criteria_rules.json").read_text(encoding="utf-8"))["rules"]


@lru_cache(maxsize=1)
def served_models() -> dict[str, dict]:
    """Model name -> its card, for the served bundles (the reading names the model that read it)."""
    return {c["name"]: c for c in (library.bundle(b) for b in library.SERVED_BUNDLES) if c}


QUALITY_PROBLEMS = {"flat line (lead off?)", "clipped", "implausible amplitude", "very noisy", "baseline wander"}
MEASURE_FIELDS = {"heart_rate_bpm": (0, 400), "rr_ms": (0, 10000), "pr_ms": (0, 1000), "qrs_ms": (0, 1000),
                  "qt_ms": (0, 2000), "qtc_bazett_ms": (0, 2000), "qtc_fridericia_ms": (0, 2000),
                  "qrs_axis_deg": (-180, 360), "beats": (0, 10000)}
MORPH_KEYS = {"st60_mv", "t_mv", "r_mv", "s_mv", "q_ms", "st_j_mv"}


def sanitize(reading) -> dict:
    """The reading reduced to what the guide uses, each value checked for type and range."""
    r = _d(reading)
    d, m, q, c, pat = _d(r.get("diagnosis")), _d(r.get("measurements")), _d(r.get("quality")), _d(r.get("criteria")), \
        _d(r.get("patient"))
    status = d.get("status") if d.get("status") in ("ok", "caution", "refused", "unavailable") else "unavailable"
    model = _d(d.get("model"))
    name = model.get("name") if model.get("name") in served_models() else ""
    version = model.get("version") if isinstance(model.get("version"), str) and re.fullmatch(r"[\w.\-]{1,20}", model["version"]) else ""
    statements = []
    for st in _l(d.get("statements")):
        st = _d(st)
        if st.get("code") not in library.findings():
            continue
        statements.append({"code": st["code"], "call": st.get("call") if st.get("call") in CALLS else None,
                           "probability": _num(st.get("probability"), 0, 1), "threshold": _num(st.get("threshold"), 0, 1),
                           "flagged": st.get("flagged") is True, "test_auc": _num(st.get("test_auc"), 0, 1)})
    leads = _d(d.get("leads"))
    routing = _d(d.get("routing"))
    meas = {"ok": m.get("ok") is True}
    for f, (lo, hi) in MEASURE_FIELDS.items():
        meas[f] = _num(m.get(f), lo, hi)
    meas["check"] = [x for x in _l(m.get("check")) if isinstance(x, str) and x in MEASURE_FIELDS]
    for f in meas["check"]:  # measured, but not believable: the number is dropped here, so nothing below can quote it
        meas[f] = None
    # a refused photo or unreadable recording has no measurements at all, whatever an older reading saved with it
    unread = status == "refused" and (q.get("verdict") == "unreadable" or _d(r.get("summary")).get("source") == "photo")
    if unread:
        meas.update({f: None for f in MEASURE_FIELDS}, ok=False, unread=True)
        c = {}
    unc = _d(_d(m.get("delineation")).get("uncertainty_ms"))
    meas["delineation"] = {"uncertainty_ms": {k: _num(unc.get(k), 0, 1000) for k in ("pr_ms", "qrs_ms", "qt_ms")},
                           "p_waves_probability": _num(_d(m.get("delineation")).get("p_waves_probability"), 0, 1)}
    sex = pat.get("sex") if isinstance(pat.get("sex"), str) else None
    sex = {"m": "m", "f": "f"}.get((sex or "").strip().lower()[:1])
    problems = {}
    for lead, v in _d(q.get("problems")).items():
        if lead in LEADS:
            problems[lead] = [x for x in _l(v) if x in QUALITY_PROBLEMS][:3] or ["a quality problem"]
    rules, doubted = [], set()
    table = rule_table()
    for ru in _l(c.get("rules")):
        ru = _d(ru)
        if ru.get("rule") in table and ru.get("status") in ("met", "not_met", "not_measurable"):
            vals = {k: _num(v) for k, v in _d(ru.get("values")).items() if isinstance(k, str) and re.fullmatch(r"\w{1,30}", k)}
            if set(vals) & set(meas["check"]):  # judged on a number we don't believe
                doubted.add(ru["rule"])
                continue
            rules.append({"rule": ru["rule"], "status": ru["status"], "values": {k: v for k, v in vals.items() if v is not None}})
    cst = []
    for x in _l(c.get("statements")):
        x = _d(x)
        if x.get("code") in library.findings() and x.get("agreement") in ("agree", "model_only", "rules_only", "not_measurable") \
                and not doubted & {y for y in _l(x.get("rules")) if isinstance(y, str)}:
            cst.append({"code": x["code"], "agreement": x["agreement"], "rules": [y for y in _l(x.get("rules")) if y in table]})
    morph = _d(c.get("morphology"))
    mleads = {}
    for lead, v in _d(morph.get("leads")).items():
        if lead in LEADS:
            v = _d(v)
            mleads[lead] = {k: _num(v.get(k), -100, 1000) for k in MORPH_KEYS}
            pattern = v.get("pattern")
            mleads[lead]["pattern"] = pattern if isinstance(pattern, str) and re.fullmatch(r"[qrsQRS']{1,8}", pattern) else None
    return {
        "diagnosis": {"status": status, "model": {"name": name, "version": version}, "statements": statements,
                      "leads": {"test_macro_auc": _num(leads.get("test_macro_auc"), 0, 1),
                                "scenario": leads.get("scenario") if leads.get("scenario") in ("full", "partial", "missing") else None},
                      "routing": {"from": routing.get("from") if routing.get("from") in served_models() else None,
                                  "value": _num(routing.get("value"), 0, 100), "above": _num(routing.get("above"), 0, 100)}},
        "measurements": meas, "patient": {"sex": sex},
        "quality": {"verdict": q.get("verdict") if q.get("verdict") in ("good", "usable", "poor", "unreadable") else None,
                    "problems": problems, "not_recorded": [x for x in _l(q.get("not_recorded")) if x in LEADS]},
        "criteria": {"rules": rules, "statements": cst,
                     "morphology": {"leads": mleads, "unusable": {k: True for k in _d(morph.get("unusable")) if k in LEADS}}},
    }


@dataclass
class Finding:
    code: str
    name: str
    call: str | None
    probability: float | None
    threshold: float | None
    flagged: bool
    test_auc: float | None
    care: str | None
    group: str | None
    word: str | None = None     # the call as it is said: "possible" for a "likely" that testing showed is often wrong
    right: int | None = None    # of the "likely" calls on test ECGs, how many were right ...
    calls: int | None = None    # ... out of how many (None: not measured for the model that read this ECG)


@dataclass
class FactSheet:
    language: str = "en"
    lens: str = "me"
    status: str = "unavailable"
    slots: dict[str, str] = field(default_factory=dict)
    cites: dict[str, dict] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)
    numbers: set[float] = field(default_factory=set)
    statements: dict[str, Finding] = field(default_factory=dict)
    likely: list[str] = field(default_factory=list)          # called likely, and the word has earned it
    possible: list[str] = field(default_factory=list)        # called likely, worded "possible" (evidence/calls.py)
    cant_tell: list[str] = field(default_factory=list)       # the notable ones (flagged), most probable first
    cant_tell_other: int = 0                                 # can't-tells below their cut-off (mostly rare findings)
    unlikely: int = 0
    asked: list[str] = field(default_factory=list)           # codes the person asked about (always on the sheet)
    finding_keys: dict[str, str] = field(default_factory=dict)  # code -> "f3"
    call_keys: dict[str, str] = field(default_factory=dict)     # code -> "c2"
    prob_keys: dict[str, str] = field(default_factory=dict)     # code -> "n7"
    testing_keys: dict[str, str] = field(default_factory=dict)  # code -> "n9" ("24 of 34")
    auc_keys: dict[str, str] = field(default_factory=dict)      # code -> "n8"
    measurement_keys: dict[str, str] = field(default_factory=dict)  # "qrs" -> "n4"
    measurements: dict[str, dict] = field(default_factory=dict)
    doubtful: dict[str, str] = field(default_factory=dict)   # "qrs" -> its label: measured, but not clearly enough to give
    measured_findings: list[dict] = field(default_factory=list)
    criteria_met: list[dict] = field(default_factory=list)
    disagreements: list[dict] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    tapped: dict | None = None
    quotes: list[str] = field(default_factory=list)          # cited texts in context (lower case), see pipeline._quoted
    model: dict = field(default_factory=dict)
    sex: str | None = None
    _n: dict[str, int] = field(default_factory=dict)

    # -- building ---------------------------------------------------------------------------------------------
    def add(self, prefix: str, value: str, cite: dict, line: str | None = None) -> str:
        self._n[prefix] = self._n.get(prefix, 0) + 1
        key = f"{prefix}{self._n[prefix]}"
        self.slots[key] = value
        self.cites[key] = cite
        self.allow_text(value)
        if line is not None:
            self.lines.append(f"{{{key}}} = {value}: {line}")
        return key

    def allow(self, *values) -> None:
        for v in values:
            f = _num(v)
            if f is not None:
                self.numbers.add(f)

    def allow_text(self, text: str) -> None:
        for m in NUM.finditer(text or ""):
            self.numbers.add(float(m.group(0).replace("−", "-").replace(",", ".")))

    # -- reading it back ----------------------------------------------------------------------------------------
    def required_names(self) -> list[str]:
        return [self.statements[c].name for c in self.asked if c in self.statements]

    def finding_names(self) -> dict[str, str]:
        """Lower-case name -> code, for every statement of the reading."""
        return {f.name.lower(): c for c, f in self.statements.items()}


def _care(code: str) -> str | None:
    f = library.findings().get(code)
    return f["care"] if f else None


def _group(code: str) -> str | None:
    f = library.findings().get(code)
    return f["group"] if f else None


def _statements(reading: dict) -> dict[str, Finding]:
    from ..evidence.calls import earned

    out: dict[str, Finding] = {}
    model = reading["diagnosis"]["model"]["name"]
    for s in reading["diagnosis"]["statements"]:
        code = s["code"]
        f = Finding(code, library.name_of(code), s["call"], s["probability"], s["threshold"], s["flagged"],
                    s["test_auc"], _care(code), _group(code), word=s["call"])
        if f.call == "likely":  # from our own results, never from what the browser sent
            e = earned(code, model)
            f.word, f.right, f.calls = e["word"], e["right"], e["calls"]
        out[code] = f
    return out


def _add_finding(sh: FactSheet, code: str, why: str) -> None:
    if code in sh.finding_keys or code not in sh.statements:
        return
    f = sh.statements[code]
    # the name, call and probability of one statement share one citation: the statement in the reading
    cite = {"kind": "finding", "code": code, "label": f.name, "field": f"diagnosis.statements.{code}",
            "call": f.word, "probability": pct(f.probability) if f.probability is not None else None}
    fk = sh.add("f", f.name, cite)
    sh.finding_keys[code] = fk
    parts = [f"finding ({why})"]
    if f.word:
        ck = sh.add("c", f.word, {**cite, "part": "call"})
        sh.call_keys[code] = ck
        parts.append(f"call {{{ck}}} = {f.word}")
        if f.calls:
            tk = sh.add("n", f"{f.right} of {f.calls}", {"kind": "model_card", "field": f"call_accuracy.{code}.likely",
                                                         "bundle": sh.model.get("name"), "label": f"{f.name}: calls right in testing"})
            sh.testing_keys[code] = tk
            parts.append(f"in testing, this call was right {{{tk}}} times")
    if f.probability is not None:
        pk = sh.add("n", pct(f.probability), {**cite, "part": "probability"})
        sh.prob_keys[code] = pk
        parts.append(f"probability {{{pk}}} = {pct(f.probability)}")
    if f.test_auc is not None:
        ak = sh.add("n", f"{f.test_auc:.3f}", {"kind": "model_card", "field": f"statements.{code}.test.auc",
                                               "bundle": sh.model.get("name"), "label": f"{f.name}: test AUC"})
        sh.auc_keys[code] = ak
        parts.append(f"test AUC {{{ak}}}")
    if sh.lens == "clinician" and f.threshold is not None:
        tk = sh.add("n", pct(f.threshold), {"kind": "reading", "field": f"diagnosis.statements.{code}.threshold",
                                            "label": f"{f.name}: cut-off"})
        parts.append(f"cut-off {{{tk}}}")
    if f.care:
        parts.append(f"care level if likely: {f.care}")
    sh.lines.append(f"{{{fk}}} = {f.name}: " + "; ".join(parts))


def _measurements(sh: FactSheet, m: dict) -> None:
    check = set(m.get("check") or [])
    for key, fld, label_en, label_hi, *_ in MEASUREMENTS:
        if fld in check or m.get("unread"):
            sh.doubtful[key] = label_hi if sh.language == "hinglish" else label_en
            sh.lines.append(f"{label_en}: measured doubtfully, no number to give; if asked, say it wasn't clear enough "
                            "on this recording")
    if not m or not m.get("ok"):
        sh.lines.append("measurements: not available for this recording")
        return
    unc = ((m.get("delineation") or {}).get("uncertainty_ms") or {})
    female_or_unknown = not (sh.sex or "").lower().startswith("m")
    qtc_limit = 460 if female_or_unknown else 450
    for key, fld, label_en, label_hi, unit, usual, lo, hi in MEASUREMENTS:
        v = _num(m.get(fld))
        if v is None:
            continue
        if key.startswith("qtc"):
            usual, hi = f"under {qtc_limit} ms", qtc_limit
        # QRS and QTc limits are "under": at the limit counts as outside; the others are inclusive ranges
        strict = key == "qrs" or key.startswith("qtc")
        outside = (lo is not None and v < lo) or (hi is not None and (v >= hi if strict else v > hi))
        ranged = lo is not None or hi is not None
        shown = f"{v:.0f} {unit}"
        label = label_hi if sh.language == "hinglish" else label_en
        nk = sh.add("n", shown, {"kind": "reading", "field": f"measurements.{fld}", "label": label_en})
        sh.allow(v)
        extra = []
        if usual:
            extra.append(f"usual {usual}")
            sh.allow_text(usual)
        if ranged:
            extra.append("OUTSIDE the usual range" if outside else "within the usual range")
        u = _num(unc.get(fld))
        if u is not None:
            extra.append(f"measurement uncertainty about {u:.0f} ms")
            sh.allow(round(u))
        sh.measurement_keys[key] = nk
        sh.measurements[key] = {"value": v, "shown": shown, "usual": usual, "outside": bool(outside), "label": label,
                                "uncertainty": u,
                                "label_en": label_en, "field": f"measurements.{fld}"}
        sh.lines.append(f"{{{nk}}} = {shown}: {label_en} (" + ", ".join(x for x in extra if x) + ")")


def build(reading: dict, *, lens: str = "me", language: str = "en", codes: list[str] | tuple = (),
          tapped: dict | None = None) -> FactSheet:
    sh = FactSheet(language=language, lens=lens)
    reading = sanitize(reading)
    d = reading["diagnosis"]
    sh.status = d["status"]
    sh.sex = reading["patient"]["sex"]
    sh.model = dict(d["model"])
    sh.statements = _statements(reading)
    sh.allow(EMERGENCY_NUMBER, 12)

    # the overall picture
    called = sorted([f for f in sh.statements.values() if f.call == "likely"], key=lambda f: -(f.probability or 0))
    likely = [f for f in called if f.word == "likely"]
    possible = [f for f in called if f.word != "likely"]
    ct = sorted([f for f in sh.statements.values() if f.call == "can't tell"], key=lambda f: -(f.probability or 0))
    notable = [f for f in ct if f.flagged][:MAX_CANT_TELL]
    sh.likely = [f.code for f in likely]
    sh.possible = [f.code for f in possible]
    sh.cant_tell = [f.code for f in notable]
    sh.cant_tell_other = len(ct) - len(notable)
    sh.unlikely = sum(f.call == "unlikely" for f in sh.statements.values())
    sh.lines.append(f"reading status: {sh.status}" + (f" (model {sh.model['name']})" if sh.model["name"] else ""))
    sh.add("n", str(len(likely)), {"kind": "reading", "field": "diagnosis.statements", "label": "likely findings"},
                    "number of findings called likely")
    sh.add("n", str(len(notable)), {"kind": "reading", "field": "diagnosis.statements", "label": "can't-tell findings"},
           "number of notable can't-tell findings (at or above their cut-off)")
    sh.add("n", str(sh.cant_tell_other), {"kind": "reading", "field": "diagnosis.statements",
                                          "label": "other can't-tell findings"},
           "other can't-tell findings, below their cut-off (mostly rare findings the models cannot rule out)")
    sh.add("n", str(sh.unlikely), {"kind": "reading", "field": "diagnosis.statements", "label": "unlikely findings"},
           "number of findings called unlikely")
    leads = d["leads"]
    auc = leads["test_macro_auc"]
    if auc is not None:
        sh.add("n", f"{auc:.3f}", {"kind": "model_card", "field": "test.macro_auc", "bundle": sh.model["name"],
                                   "label": "model test AUC (all findings)"},
               f"the model's test AUC over all findings, PTB-XL test fold ({leads.get('scenario') or 'full'} leads)")
        sh.allow(auc)

    for f in likely:
        _add_finding(sh, f.code, "called likely")
    for f in possible:
        _add_finding(sh, f.code, "called possible: the models flagged it, but in testing such flags were often wrong")
    for f in notable:
        _add_finding(sh, f.code, "can't tell, at or above its cut-off")
    sh.asked = [c for c in codes if c in sh.statements]
    for c in sh.asked:
        _add_finding(sh, c, "the person asked about it")

    _measurements(sh, reading["measurements"])

    # findings defined by a measurement: recomputed from the (checked) numbers with our own rules and words
    from ..measured_findings import findings as measured

    for mf in measured(reading["measurements"], sh.sex):
        name, value, definition = mf["name"], mf["value"], mf["definition"]
        k = sh.add("f", name, {"kind": "reading", "field": f"measured_findings.{mf.get('code')}", "label": name},
                   f"measured finding (by rule on the measurements): {value}; definition: {definition}")
        sh.allow_text(value + " " + definition)
        sh.measured_findings.append({"code": mf.get("code"), "name": name, "value": value, "definition": definition,
                                     "key": k})

    crit = reading["criteria"]
    table = rule_table()
    for r in crit["rules"]:
        if r["status"] == "met" and not r["rule"].endswith("_any"):
            vals = r["values"]
            shown = ", ".join(f"{k} {v:g}" for k, v in list(vals.items())[:6])
            name = table[r["rule"]]["name"]
            k = sh.add("s", name, {"kind": "criteria", "field": f"criteria.rules.{r['rule']}", "label": name,
                                   "rule": r["rule"]},
                       f"textbook rule met ({table[r['rule']]['source'][:90]}){': ' + shown if shown else ''}")
            sh.allow(*vals.values())
            sh.criteria_met.append({"rule": r["rule"], "name": name, "key": k})
    for s in crit["statements"]:
        code, ag = s["code"], s["agreement"]
        if code in sh.statements and ag in ("model_only", "rules_only") and len(sh.disagreements) < MAX_DISAGREEMENTS:
            rules = [table[r]["name"] for r in s["rules"]][:3]
            sh.disagreements.append({"code": code, "agreement": ag, "rules": rules})
            _add_finding(sh, code, "textbook rules and model disagree")
            sh.lines.append(f"{{{sh.finding_keys[code]}}}: " + (
                "the textbook rules are met but the models do not call it likely" if ag == "rules_only"
                else f"the models call it {sh.statements[code].word} but the textbook rules are not met"))

    q = reading["quality"]
    sh.quality = q
    if q.get("verdict"):
        problems = "; ".join(f"{k}: {', '.join(v)}" for k, v in sh.quality["problems"].items()) or "none"
        sh.add("s", str(q.get("verdict"))[:20], {"kind": "reading", "field": "quality.verdict", "label": "recording quality"},
               f"recording quality (problems: {problems}; leads not recorded: "
               f"{', '.join(sh.quality['not_recorded']) or 'none'})")

    # notes rebuilt from numbers, limitations from our own model card: never the request's own words
    rt = d["routing"]
    if rt["from"] and rt["value"] is not None:
        sh.notes.append(f"Baseline wander measured at {rt['value']:.2f} mV, so this ECG was read by models trained "
                        f"with baseline wander.")
    if q["problems"]:
        sh.notes.append("Some leads have quality problems: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in q["problems"].items()) + ".")
    for n in sh.notes:
        sh.allow_text(n)
    if sh.notes:
        sh.lines.append("reading notes: " + " | ".join(sh.notes))
    card = served_models().get(sh.model["name"]) or served_models().get(rt["from"] or "") or {}
    sh.limitations = [str(x) for x in card.get("limitations", [])][:4]
    for x in sh.limitations:
        sh.allow_text(x)
    if sh.limitations:
        sh.lines.append("model limitations: " + " | ".join(sh.limitations))

    if tapped:
        _tapped(sh, tapped, crit)
    return sh


def _tapped(sh: FactSheet, tapped: dict, crit: dict) -> None:
    lead = tapped.get("lead") if isinstance(_d(tapped).get("lead"), str) else ""
    lead = lead if lead in LEADS else None
    wave_key = re.sub(r"[^a-z]", "", str(tapped.get("wave") or "").lower())
    wave_key = {"pwave": "p", "twave": "t", "uwave": "u", "stsegment": "st", "prsegment": "pr", "qrscomplex": "qrs",
                "tpsegment": "tp", "baseline": "between"}.get(wave_key, wave_key)
    name, related = WAVES.get(wave_key, (None, []))
    tapped = _d(tapped)
    t_ms = _num(tapped.get("t_ms"), 0, 600_000)
    info = {"lead": lead, "wave": wave_key if name else None, "wave_name": name, "t_ms": t_ms, "readable": True}
    morph = crit["morphology"]["leads"].get(lead or "")
    unusable = crit["morphology"]["unusable"].get(lead or "")
    if wave_key == "noise" or lead in sh.quality.get("not_recorded", []) or unusable:
        info["readable"] = False
    parts = [f"the person tapped the {name or 'trace'}" + (f" in lead {lead}" if lead else "")]
    if t_ms is not None:
        sec = round(t_ms / 1000, 1)
        sh.allow(sec, round(t_ms))
        parts.append(f"at {sec:g} s")
    if not info["readable"]:
        parts.append("this part could not be read well (noise, or a lead not recorded)")
    tk = sh.add("s", f"{name or 'trace'}" + (f" in lead {lead}" if lead else ""),
                {"kind": "reading", "field": "tapped", "label": "the part you tapped"}, "; ".join(parts))
    info["key"] = tk
    for r in related:
        if r in sh.measurement_keys:
            sh.lines.append(f"related to the tapped part: {{{sh.measurement_keys[r]}}} ({sh.measurements[r]['label_en']})")
    if morph and info["readable"]:
        keep = {"st60_mv": "ST level 60 ms after the QRS", "t_mv": "T-wave height", "r_mv": "R-wave height",
                "s_mv": "S-wave depth", "q_ms": "Q-wave width"}
        pick = {"st": ["st60_mv"], "t": ["t_mv"], "qrs": ["r_mv", "s_mv", "q_ms"], "pr": [], "p": []}.get(wave_key, [])
        for k in pick:
            v = _num(morph.get(k))
            if v is None:
                continue
            shown = f"{v:.2f} mV" if k.endswith("_mv") else f"{v:.0f} ms"
            sh.add("n", shown, {"kind": "reading", "field": f"criteria.morphology.leads.{lead}.{k}",
                                "label": f"{keep[k]}, lead {lead}"}, f"{keep[k]} in lead {lead}")
            sh.allow(v)
        if morph.get("pattern") and wave_key == "qrs":
            sh.lines.append(f"QRS shape in lead {lead}: {morph['pattern']}")
    sh.tapped = info


def prompt_block(sh: FactSheet) -> str:
    return "\n".join(sh.lines)
