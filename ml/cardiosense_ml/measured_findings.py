"""Findings defined by a measurement, stated with their definition (shown next to the classifier, never instead of it).

Why: a classifier inherits its training set's labelling habits; a stated definition travels. On CODE-test the rule
"PR > 200 ms" applied to the learned-delineation PR found first-degree AV block with F1 0.80 against the classifier's
0.50 (cardiologists 0.83/0.93); on PTB-XL, whose cardiologists labelled 1AVB more sparingly, the same rule scores 0.46
(GE 12SL's own PR: 0.45). Both views are shown, each with what it is based on (FINDINGS, 15 Dec 2026).

Definitions (AHA/ACCF/HRS 2009 recommendations for the standardisation of the ECG unless noted):
  first-degree AV block   PR > 200 ms, P waves present
  tachycardia             heart rate > 100 bpm
  bradycardia             heart rate < 60 bpm (the 2009 recommendation suggests < 50; both are stated)
  wide QRS                QRS >= 120 ms
  prolonged QTc (Bazett)  >= 450 ms men, >= 460 ms women; sex unknown: >= 460 ms; less reliable above 100 bpm
"""
from __future__ import annotations

import math


def _num(m: dict, key: str) -> float | None:
    if key in (m.get("check") or []):  # more likely a failed measurement than a finding (measure.PLAUSIBLE)
        return None
    v = m.get(key)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def findings(measurements: dict, sex: str | None = None) -> list[dict]:
    """measurements: measure()/measure_learned() output. Returns findings with value, definition and caveats."""
    m = measurements or {}
    if not m.get("ok"):
        return []
    out = []
    hr, pr, qrs = _num(m, "heart_rate_bpm"), _num(m, "pr_ms"), _num(m, "qrs_ms")
    qtc = _num(m, "qtc_bazett_ms")
    p_waves = (m.get("delineation") or {}).get("p_waves_probability")
    if pr is not None and pr > 200 and (p_waves is None or p_waves >= 0.5):
        out.append({"code": "1AVB", "name": "First-degree AV block", "value": f"PR {pr:.0f} ms",
                    "definition": "PR interval > 200 ms with P waves present"})
    if hr is not None and hr > 100:
        out.append({"code": "TACHY", "name": "Tachycardia", "value": f"{hr:.0f} bpm",
                    "definition": "heart rate > 100 bpm (the rhythm itself is read by the model)"})
    if hr is not None and hr < 60:
        out.append({"code": "BRADY", "name": "Bradycardia", "value": f"{hr:.0f} bpm",
                    "definition": "heart rate < 60 bpm" + (" (also < 50 bpm, the 2009 AHA/ACCF/HRS threshold)"
                                                           if hr < 50 else " (not < 50 bpm, the 2009 AHA/ACCF/HRS threshold)")})
    if qrs is not None and qrs >= 120:
        out.append({"code": "WIDEQRS", "name": "Wide QRS", "value": f"QRS {qrs:.0f} ms",
                    "definition": "QRS duration >= 120 ms (as in bundle branch block or ventricular conduction delay)"})
    limit = {"m": 450, "f": 460}.get((sex or "").lower()[:1], 460)
    if qtc is not None and qtc >= limit:
        f = {"code": "LNGQTc", "name": "Prolonged QTc", "value": f"QTc {qtc:.0f} ms (Bazett)",
             "definition": f"QTc >= {limit} ms ({'men' if limit == 450 else 'women, or sex unknown'})"}
        if hr is not None and hr > 100:
            f["caveat"] = "Bazett's correction over-corrects above 100 bpm"
        out.append(f)
    return out
