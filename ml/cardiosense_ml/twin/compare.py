"""What differs between two median beats, and which differences are worth pointing at.

Two healthy people never have the same beat, so a difference is only pointed at ("notable") when it is larger than
normal people show against their own nearest normal twin (calibrated on PTB-XL fold 9, build.calibrate):

  ratio(feature, lead)  = |you - twin| / the 95th percentile of the same difference between normal pairs
  score(segment)        = the largest ratio of the segment's features / the 98.75th percentile of that maximum between
                          normal pairs (5% shared over the four segments, so about 5% of normal ECGs get any highlight)
  notable               = score > 1

Segments: P (P wave and PR interval), QRS, ST (end of QRS to 80 ms later, read at 60 ms) and T (T height, QTc).
The P segment is not compared without P waves or where there is no PR to speak of (atrial fibrillation or flutter,
paced rhythm, second- and third-degree block).
"""
from __future__ import annotations

import math

import numpy as np

from ..measure import LEADS

SEGMENTS = ("P", "QRS", "ST", "T")
SEGMENT_NAMES = {"P": "P wave and PR interval", "QRS": "QRS complex", "ST": "ST segment", "T": "T wave"}
# segment -> (interval features, per-lead features)
FEATURES = {"P": (("pr_ms",), ("p_mv",)), "QRS": (("qrs_ms",), ("r_mv", "s_mv", "q_mv")),
            "ST": ((), ("st60_mv",)), "T": (("qtc_ms",), ("t_mv",))}
# the smallest usual variation allowed, so that a very uniform feature cannot make a tiny difference notable
FLOOR = {"pr_ms": 10.0, "qrs_ms": 8.0, "qtc_ms": 10.0, "p_mv": 0.03, "r_mv": 0.1, "s_mv": 0.1, "q_mv": 0.05,
         "st60_mv": 0.03, "t_mv": 0.05}
TOP_LEADS = 3

_NAMES = {"pr_ms": "PR interval", "qrs_ms": "QRS duration", "qtc_ms": "QTc (Fridericia)", "p_mv": "P wave",
          "r_mv": "R wave", "s_mv": "S wave", "q_mv": "Q wave", "st60_mv": "ST level", "t_mv": "T wave"}


def _ok(v) -> bool:
    return v is not None and math.isfinite(v)


def raw_differences(you: dict, twin: dict, p_ok: bool = True) -> dict[str, dict[tuple[str, str | None], float]]:
    """{segment: {(feature, lead or None): you - twin}} for everything measured in both."""
    out: dict = {s: {} for s in SEGMENTS}
    for s in SEGMENTS:
        if s == "P" and not p_ok:
            continue
        for f in FEATURES[s][0]:
            a, b = you["intervals"].get(f), twin["intervals"].get(f)
            if _ok(a) and _ok(b):
                out[s][(f, None)] = a - b
        for f in FEATURES[s][1]:
            for j, lead in enumerate(LEADS):
                a, b = you["amps"][f][j], twin["amps"][f][j]
                if _ok(a) and _ok(b):
                    out[s][(f, lead)] = a - b
    return out


def key(feature: str, lead: str | None) -> str:
    return feature if lead is None else f"{feature}:{lead}"


def ratios(diffs: dict, usual: dict[str, float]) -> dict[str, dict]:
    return {s: {k: abs(d) / max(usual[key(*k)], FLOOR[k[0]]) for k, d in dd.items()} for s, dd in diffs.items()}


def calibrate(pairs: list[dict]) -> dict:
    """pairs: raw_differences() between normal people and their own twins. {"usual", "segment_max"}."""
    pool: dict[str, list[float]] = {}
    for p in pairs:
        for dd in p.values():
            for k, d in dd.items():
                pool.setdefault(key(*k), []).append(abs(d))
    usual = {k: float(np.percentile(v, 95)) for k, v in pool.items()}
    tops: dict[str, list[float]] = {s: [] for s in SEGMENTS}
    for p in pairs:
        for s, rr in ratios(p, usual).items():
            if rr:
                tops[s].append(max(rr.values()))
    share = 100.0 * (1 - 0.05 / len(SEGMENTS))
    return {"usual": usual, "segment_max": {s: float(np.percentile(v, share)) for s, v in tops.items()},
            "n_pairs": len(pairs)}


def all_downward(side: dict, j: int) -> bool:
    """A QS complex: no upward wave at all in this lead. criteria.lead_morphology stores its depth as the Q wave's, but it
    is not a Q wave, and calling it one would suggest an old heart attack."""
    return side["amps"]["r_mv"][j] == 0 and (side["amps"]["q_mv"][j] or 0) > 0


def _sentence(f: str, lead: str | None, a: float, b: float, down: str | None = None) -> str:
    d = a - b
    if f.endswith("_ms"):
        words = {"pr_ms": ("longer", "shorter"), "qrs_ms": ("wider", "narrower"), "qtc_ms": ("longer", "shorter")}[f]
        what = {"pr_ms": "PR interval", "qrs_ms": "QRS", "qtc_ms": "QT interval, corrected for rate,"}[f]
        if round(abs(d)) == 0:
            return f"Your {what} is the same length ({a:.0f} ms)."
        return f"Your {what} is {abs(d):.0f} ms {words[int(d < 0)]} here ({a:.0f} ms, theirs {b:.0f} ms)."
    mv = lambda v: f"{round(v, 2) + 0.0:.2f} mV"  # + 0.0: never "-0.00"
    if down == "both":
        return f"Your QRS and theirs both point only downward in {lead} (yours {mv(a)} deep, theirs {mv(b)})."
    if down:
        whose, other = (("Your", "theirs"), ("Their", "yours"))[down == "twin"]
        return f"{whose} QRS in {lead} points only downward ({mv(a if down == 'you' else b)} deep), {other} does not."
    if f == "st60_mv":
        return f"Your ST segment in {lead} sits {mv(abs(d))} {'higher' if d > 0 else 'lower'} ({mv(a)}, theirs {mv(b)})."
    if f in ("t_mv", "p_mv"):
        wave = "T wave" if f == "t_mv" else "P wave"
        floor = FLOOR[f]
        if a * b < 0 and min(abs(a), abs(b)) >= floor:
            way = "down" if a < 0 else "up"
            return f"Your {wave} in {lead} points {way}, theirs points {'up' if way == 'down' else 'down'} ({mv(a)}, theirs {mv(b)})."
        return f"Your {wave} in {lead} is {mv(abs(d))} {'higher' if d > 0 else 'lower'} ({mv(a)}, theirs {mv(b)})."
    wave, words = {"r_mv": ("R wave", ("taller", "smaller")), "s_mv": ("S wave", ("deeper", "shallower")),
                   "q_mv": ("Q wave", ("deeper", "shallower"))}[f]
    return f"Your {wave} in {lead} is {mv(abs(d))} {words[int(d < 0)]} ({mv(a)}, theirs {mv(b)})."


def compare(you: dict, twin: dict, cal: dict, p_ok: bool = True, notable_allowed: bool = True) -> dict:
    """{"segments": [...], "differences": [...]}: the segments with their scores, and every interval plus the notable
    wave heights (at most TOP_LEADS leads per feature), most notable first. notable_allowed=False (a normal reading):
    nothing is marked notable and only the intervals are listed."""
    diffs = raw_differences(you, twin, p_ok)
    rr = ratios(diffs, cal["usual"])
    segments, rows = [], []
    for s in SEGMENTS:
        thr = cal["segment_max"][s]
        top = max(rr[s].values()) if rr[s] else None
        score = None if top is None else top / thr
        notable = bool(notable_allowed and score is not None and score > 1)
        items = []
        for (f, lead), d in diffs[s].items():
            a = you["intervals"][f] if lead is None else you["amps"][f][LEADS.index(lead)]
            b = twin["intervals"][f] if lead is None else twin["amps"][f][LEADS.index(lead)]
            sc = rr[s][(f, lead)] / thr
            down = None
            if f == "q_mv":
                y, t = (all_downward(x, LEADS.index(lead)) for x in (you, twin))
                down = "both" if y and t else "you" if y else "twin" if t else None
            items.append({"segment": s, "feature": f, "name": "QS complex" if down else _NAMES[f], "lead": lead,
                          "only_downward": down,
                          "you": round(a, 3), "twin": round(b, 3), "diff": round(d, 3),
                          "unit": "ms" if f.endswith("_ms") else "mV",
                          "usual": round(max(cal["usual"][key(f, lead)], FLOOR[f]) * thr, 3),
                          "score": round(sc, 3), "notable": bool(notable_allowed and sc > 1),
                          "text": _sentence(f, lead, a, b, down)})
        leads = [i["lead"] for i in sorted(items, key=lambda i: -i["score"]) if i["notable"] and i["lead"]]
        segments.append({"id": s, "name": SEGMENT_NAMES[s], "compared": bool(items),
                         "score": None if score is None else round(score, 3), "notable": notable,
                         "leads": list(dict.fromkeys(leads))})
        for f in FEATURES[s][0]:
            rows += [i for i in items if i["feature"] == f]
        for f in FEATURES[s][1]:
            rows += sorted((i for i in items if i["feature"] == f and i["notable"]), key=lambda i: -i["score"])[:TOP_LEADS]
    rows.sort(key=lambda i: (not i["notable"], -i["score"]))
    return {"segments": segments, "differences": rows}
