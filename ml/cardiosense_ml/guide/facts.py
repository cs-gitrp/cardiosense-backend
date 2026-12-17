"""The reading as a compact fact sheet: what the guide may say, each piece with its placeholder and its source.

    sheet = build(reading, codes=["CRBBB"], tapped={"lead": "V2", "t_ms": 1240, "wave": "T"})
    sheet.slots   {"n1": "81 bpm", "f1": "Complete right bundle branch block", "c1": "likely", ...}
    sheet.cites   {"n1": {"kind": "reading", "field": "measurements.heart_rate_bpm", ...}, ...}
    sheet.lines   the fact lines the model sees ("n1 = 81 bpm: heart rate (usual 60-100 bpm)")
    sheet.numbers every number an answer may contain (the facts' own values, usual ranges, 112)

Names come from our own model card by statement code, never from text inside the reading: a reading sent by a
browser is untrusted, so only its numbers and codes are used.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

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


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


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
    likely: list[str] = field(default_factory=list)
    cant_tell: list[str] = field(default_factory=list)       # the notable ones (flagged), most probable first
    cant_tell_other: int = 0                                 # can't-tells below their cut-off (mostly rare findings)
    unlikely: int = 0
    asked: list[str] = field(default_factory=list)           # codes the person asked about (always on the sheet)
    finding_keys: dict[str, str] = field(default_factory=dict)  # code -> "f3"
    call_keys: dict[str, str] = field(default_factory=dict)     # code -> "c2"
    prob_keys: dict[str, str] = field(default_factory=dict)     # code -> "n7"
    auc_keys: dict[str, str] = field(default_factory=dict)      # code -> "n8"
    measurement_keys: dict[str, str] = field(default_factory=dict)  # "qrs" -> "n4"
    measurements: dict[str, dict] = field(default_factory=dict)
    measured_findings: list[dict] = field(default_factory=list)
    criteria_met: list[dict] = field(default_factory=list)
    disagreements: list[dict] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    tapped: dict | None = None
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
    out: dict[str, Finding] = {}
    for s in (reading.get("diagnosis") or {}).get("statements") or []:
        code = str(s.get("code", ""))
        if code not in library.findings():
            continue  # only statements our library and model card know; never free text from the request
        call = s.get("call") if s.get("call") in CALLS else None
        out[code] = Finding(code, library.name_of(code), call, _num(s.get("probability")), _num(s.get("threshold")),
                            bool(s.get("flagged")), _num(s.get("test_auc")), _care(code), _group(code))
    return out


def _add_finding(sh: FactSheet, code: str, why: str) -> None:
    if code in sh.finding_keys or code not in sh.statements:
        return
    f = sh.statements[code]
    # the name, call and probability of one statement share one citation: the statement in the reading
    cite = {"kind": "finding", "code": code, "label": f.name, "field": f"diagnosis.statements.{code}",
            "call": f.call, "probability": pct(f.probability) if f.probability is not None else None}
    fk = sh.add("f", f.name, cite)
    sh.finding_keys[code] = fk
    parts = [f"finding ({why})"]
    if f.call:
        ck = sh.add("c", f.call, {**cite, "part": "call"})
        sh.call_keys[code] = ck
        parts.append(f"call {{{ck}}} = {f.call}")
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
    if not m or not m.get("ok"):
        sh.lines.append("measurements: not available for this recording")
        return
    unc = ((m.get("delineation") or {}).get("uncertainty_ms") or {})
    checks = set(m.get("check") or [])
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
        if fld in checks:
            extra.append("flagged to double-check")
        sh.measurement_keys[key] = nk
        sh.measurements[key] = {"value": v, "shown": shown, "usual": usual, "outside": bool(outside), "label": label,
                                "uncertainty": u,
                                "label_en": label_en, "field": f"measurements.{fld}"}
        sh.lines.append(f"{{{nk}}} = {shown}: {label_en} (" + ", ".join(x for x in extra if x) + ")")


def build(reading: dict, *, lens: str = "me", language: str = "en", codes: list[str] | tuple = (),
          tapped: dict | None = None) -> FactSheet:
    sh = FactSheet(language=language, lens=lens)
    reading = reading if isinstance(reading, dict) else {}
    d = reading.get("diagnosis") or {}
    sh.status = str(d.get("status") or "unavailable")
    sh.sex = ((reading.get("patient") or {}).get("sex") or None)
    model = d.get("model") or {}
    sh.model = {"name": str(model.get("name") or "")[:60], "version": str(model.get("version") or "")[:20]}
    sh.statements = _statements(reading)
    sh.allow(EMERGENCY_NUMBER, 12)

    # the overall picture
    likely = sorted([f for f in sh.statements.values() if f.call == "likely"], key=lambda f: -(f.probability or 0))
    ct = sorted([f for f in sh.statements.values() if f.call == "can't tell"], key=lambda f: -(f.probability or 0))
    notable = [f for f in ct if f.flagged][:MAX_CANT_TELL]
    sh.likely = [f.code for f in likely]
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
    leads = d.get("leads") or {}
    auc = _num(leads.get("test_macro_auc"))
    if auc is not None:
        sh.add("n", f"{auc:.3f}", {"kind": "model_card", "field": "test.macro_auc", "bundle": sh.model["name"],
                                   "label": "model test AUC (all findings)"},
               f"the model's test AUC over all findings, PTB-XL test fold ({leads.get('scenario') or 'full'} leads)")
        sh.allow(auc)

    for f in likely:
        _add_finding(sh, f.code, "called likely")
    for f in notable:
        _add_finding(sh, f.code, "can't tell, at or above its cut-off")
    sh.asked = [c for c in codes if c in sh.statements]
    for c in sh.asked:
        _add_finding(sh, c, "the person asked about it")

    _measurements(sh, reading.get("measurements") or {})

    for mf in (reading.get("measured_findings") or [])[:8]:
        name, value, definition = (str(mf.get(k) or "")[:120] for k in ("name", "value", "definition"))
        if not name:
            continue
        k = sh.add("f", name, {"kind": "reading", "field": f"measured_findings.{mf.get('code')}", "label": name},
                   f"measured finding (by rule on the measurements): {value}; definition: {definition}")
        sh.allow_text(value + " " + definition)
        sh.measured_findings.append({"code": mf.get("code"), "name": name, "value": value, "definition": definition,
                                     "key": k})

    crit = reading.get("criteria") or {}
    rule_names = {r.get("rule"): r for r in crit.get("rules") or []}
    for r in crit.get("rules") or []:
        if r.get("status") == "met" and not str(r.get("rule", "")).endswith("_any"):
            vals = {k: v for k, v in (r.get("values") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            shown = ", ".join(f"{k} {v:g}" for k, v in list(vals.items())[:6])
            k = sh.add("s", str(r.get("name") or r.get("rule"))[:80],
                       {"kind": "criteria", "field": f"criteria.rules.{r.get('rule')}", "label": str(r.get("name"))[:80]},
                       f"textbook rule met ({str(r.get('source') or '').split(':')[0][:90]}){': ' + shown if shown else ''}")
            sh.allow(*vals.values())
            sh.criteria_met.append({"rule": r.get("rule"), "name": r.get("name"), "key": k})
    for s in crit.get("statements") or []:
        code, ag = s.get("code"), s.get("agreement")
        if code in sh.statements and ag in ("model_only", "rules_only") and len(sh.disagreements) < MAX_DISAGREEMENTS:
            rules = [str((rule_names.get(r) or {}).get("name") or r) for r in s.get("rules") or []][:3]
            sh.disagreements.append({"code": code, "agreement": ag, "rules": rules})
            _add_finding(sh, code, "textbook rules and model disagree")
            sh.lines.append(f"{{{sh.finding_keys[code]}}}: " + (
                "the textbook rules are met but the models do not call it likely" if ag == "rules_only"
                else "the models call it likely but the textbook rules are not met"))

    q = reading.get("quality") or {}
    sh.quality = {"verdict": q.get("verdict"), "problems": {str(k)[:4]: [str(x)[:40] for x in v][:3]
                                                             for k, v in (q.get("problems") or {}).items()
                                                             if str(k) in LEADS},
                  "not_recorded": [x for x in q.get("not_recorded") or [] if x in LEADS]}
    if q.get("verdict"):
        problems = "; ".join(f"{k}: {', '.join(v)}" for k, v in sh.quality["problems"].items()) or "none"
        sh.add("s", str(q.get("verdict"))[:20], {"kind": "reading", "field": "quality.verdict", "label": "recording quality"},
               f"recording quality (problems: {problems}; leads not recorded: "
               f"{', '.join(sh.quality['not_recorded']) or 'none'})")

    sh.notes = [str(n)[:300] for n in (d.get("notes") or [])[:6]]
    for n in sh.notes:
        sh.allow_text(n)
    if sh.notes:
        sh.lines.append("reading notes: " + " | ".join(sh.notes))
    sh.limitations = [str(x)[:300] for x in (d.get("limitations") or [])[:4]]
    for x in sh.limitations:
        sh.allow_text(x)
    if sh.limitations:
        sh.lines.append("model limitations: " + " | ".join(sh.limitations))

    if tapped:
        _tapped(sh, tapped, crit)
    return sh


def _tapped(sh: FactSheet, tapped: dict, crit: dict) -> None:
    lead = str(tapped.get("lead") or "")
    lead = lead if lead in LEADS else None
    wave_key = re.sub(r"[^a-z]", "", str(tapped.get("wave") or "").lower())
    wave_key = {"pwave": "p", "twave": "t", "uwave": "u", "stsegment": "st", "prsegment": "pr", "qrscomplex": "qrs",
                "tpsegment": "tp", "baseline": "between"}.get(wave_key, wave_key)
    name, related = WAVES.get(wave_key, (None, []))
    t_ms = _num(tapped.get("t_ms"))
    info = {"lead": lead, "wave": wave_key if name else None, "wave_name": name, "t_ms": t_ms, "readable": True}
    morph = ((crit.get("morphology") or {}).get("leads") or {}).get(lead or "", None)
    unusable = ((crit.get("morphology") or {}).get("unusable") or {}).get(lead or "")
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
            sh.lines.append(f"QRS shape in lead {lead}: {str(morph.get('pattern'))[:10]}")
    sh.tapped = info


def prompt_block(sh: FactSheet) -> str:
    return "\n".join(sh.lines)
