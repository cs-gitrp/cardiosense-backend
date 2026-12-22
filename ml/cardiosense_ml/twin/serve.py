"""The "twin" block of a reading: a real normal ECG next to this one, or the plain reason there is none.

status
  ok            a twin, with the differences larger than two normal people usually show marked "notable" (possibly none)
  reads_normal  the product reads this ECG as normal: the twin is still given, but nothing is marked, because there is
                no abnormality to explain
  unavailable   no twin; reason.code says why: refused, needs_full_12_leads, not_measured, no_close_rate,
                no_close_axis, no_close_match, photo (traced from an image: only recorded signals were tested),
                child (the library is adults)
The wording never says "your heart without the problem": the twin is another person (NOTE).
"""
from __future__ import annotations

import math

import numpy as np

from ..measure import LEADS
from . import compare as C
from .beat import N_PRE, OUT_FS, describe, p_probability
from .library import Library, NoMatch, axis_difference, clamp_axis
from .reading import no_p_rhythm, p_comparable, reads_normal

VERSION = 1
NOTE = ("This is another person's real ECG that cardiologists called normal, the nearest to yours at a similar heart rate "
        "and electrical axis. It is not what your own heart should look like, and a difference is not a diagnosis.")
ATTRIBUTION = {"source": "PTB-XL 1.0.3, Wagner et al., Scientific Data 2020", "licence": "CC BY 4.0",
               "url": "https://physionet.org/content/ptb-xl/1.0.3/", "changes": "median beat, resampled to 250 Hz"}
RHYTHMS = {"AFIB": "atrial fibrillation", "AFLT": "atrial flutter", "SVTAC": "a fast rhythm from above the ventricles",
           "PSVT": "a fast rhythm from above the ventricles", "PACE": "a pacemaker's rhythm",
           "2AVB": "a block between the upper and lower chambers", "3AVB": "a block between the upper and lower chambers"}
MIXED_BEATS = ("PVC", "PAC", "BIGU", "TRIGU", "SVARR")


MIN_AGE = 18  # younger hearts have other normal rates, axes and T waves; the library has too few of them to be fair
UNSURE = ("Doctors called this person's ECG normal, but our own model was less sure about it. Take small differences "
          "lightly.")
PARTS = (("BBB", "bundle branch blocks"), ("1AVB", "long PR intervals"), ("LVH", "readings of a thick heart muscle"),
         ("STTC", "ST and T wave changes"))


def limits(card: dict) -> str | None:
    """How often the marks point at the right part, from the card's fold-10 results."""
    v = (card or {}).get("validation")
    if not v:
        return None
    said = [f"{round(100 * v['V4_segment'][g]['share'])} of 100 {name}" for g, name in PARTS]
    return (f"A mark means a difference larger than normal people usually show. No mark does not mean nothing is there: "
            f"in our test, marks pointed at the right part in {said[0]}, but in only {said[1]}, {said[2]} and {said[3]}.")


def unavailable(code: str, text: str) -> dict:
    return {"version": VERSION, "status": "unavailable", "reason": {"code": code, "text": text}, "match": None,
            "twin": None, "beat": None, "segments": [], "differences": [], "p_wave": None, "notes": [],
            "note": NOTE, "limits": None, "attribution": None}


def _p_wave(m: dict, pr, diagnosis: dict) -> dict:
    """Whether P waves and the PR interval are compared, and if not, why."""
    if p_comparable(pr, p_probability(m), diagnosis):
        return {"compared": True, "reason": None}
    code = no_p_rhythm(diagnosis)
    st = {s["code"]: s for s in diagnosis.get("statements") or []}
    if code and st[code].get("call") not in ("likely", None):  # over its cut-off, but not a call: do not name it
        return {"compared": False, "reason": "P waves are not compared: we could not be sure there is a steady P wave "
                                             "before each beat here."}
    if code:
        return {"compared": False, "reason": f"P waves are not compared: this reads as {RHYTHMS[code]}, where there is "
                                             "no steady P wave before each beat to compare."}
    return {"compared": False, "reason": "P waves are not compared: we found no clear P wave before the beats here."}


def _track(wave: np.ndarray, unusable: dict) -> list:
    """[leads][time] mV, rounded to 1 uV; None for a lead that cannot be read."""
    return [None if name in unusable else [round(float(v), 3) for v in wave[:, j]] for j, name in enumerate(LEADS)]


def _spans(b: dict) -> dict:
    """Where each segment lies, in ms from QRS onset (None: not found)."""
    off = b["qrs_off"]
    j80 = off + 80.0
    end = b["t_off"] if b["t_off"] is not None and b["t_off"] > j80 else None
    r = lambda a, z: None if a is None or z is None else [round(a, 1), round(z, 1)]
    return {"P": r(b["p_on"], 0.0), "QRS": r(0.0, off), "ST": r(off, j80), "T": r(j80, end)}


def twin_block(library: Library, z: np.ndarray, sig: np.ndarray, fs: float, measurements: dict, quality: dict,
               diagnosis: dict, measured: list[dict], sex=None, age=None) -> dict:
    """sig, fs: criteria.measurement_signal(); z: the ECG's embedding as the map holds it."""
    you = describe(sig, fs, measurements, quality)
    if not you["ok"]:
        return unavailable("not_measured", f"We could not measure a clean average beat here ({you['reason']}).")
    iv = you["intervals"]
    if iv["heart_rate_bpm"] is None or iv["axis_deg"] is None or len(you["unusable"]) > 3:
        return unavailable("not_measured", "The heart rate, the electrical axis or too many leads could not be measured "
                                           "well enough to look for a matching normal ECG.")
    try:
        t = library.find(z, iv["heart_rate_bpm"], iv["axis_deg"], sex, age, wave=you["wave"])
    except NoMatch as e:
        return unavailable(e.code, e.text)
    twin = library.person(t["row"])
    normal = reads_normal(diagnosis, measured)
    p = _p_wave(measurements, iv["pr_ms"], diagnosis)
    c = C.compare(you, twin, library.cal, p["compared"], notable_allowed=not normal)
    a, b = _spans(you["bounds_ms"]), _spans(twin["bounds_ms"])
    for s in c["segments"]:
        s["you_ms"], s["twin_ms"] = a[s["id"]], b[s["id"]]
    target = clamp_axis(iv["axis_deg"])
    axis_moved = target != iv["axis_deg"]
    ti = twin["intervals"]
    notes = []
    if axis_moved:
        notes.append(f"Your electrical axis ({iv['axis_deg']:.0f} degrees) is outside the usual -30 to 90, so the twin was "
                     f"matched to the nearest usual axis. The axis itself is one of the differences "
                     f"(theirs is {ti['axis_deg']:.0f} degrees).")
    if you["unusable"]:
        notes.append(f"Not compared because of recording problems: {', '.join(you['unusable'])}.")
    st = {s["code"]: s for s in diagnosis.get("statements") or []}
    if no_p_rhythm(diagnosis) == "PACE":
        notes.append("Your beats may be set off by a pacemaker. Paced beats are wide by nature, so they differ from any "
                     "unpaced normal beat.")
    if any((st.get(k) or {}).get("call") == "likely" for k in MIXED_BEATS):
        notes.append("Your ECG has extra or irregular beats. This is your typical beat; the extra ones are not shown.")
    if twin["model_reads_normal"] is False:
        notes.append(UNSURE)
    if normal:
        notes.append("Your ECG reads as normal, so there is little to show: what differs here is ordinary variation "
                     "between two people.")
    elif not any(s["notable"] for s in c["segments"]):
        notes.append("No difference here is larger than two normal people usually show. That does not undo the reading: "
                     "some findings are about rhythm, or are too small to show in one average beat.")
    num = lambda v, n=1: None if v is None or not math.isfinite(v) else round(float(v), n)
    pair = lambda k: {"you": num(iv[k]), "twin": num(ti[k])}
    return {
        "version": VERSION, "status": "reads_normal" if normal else "ok", "reason": None,
        "twin": {"ecg_id": twin["ecg_id"], "age": None if twin["age"] is None else int(twin["age"]), "sex": twin["sex"],
                 "model_reads_normal": twin["model_reads_normal"]},
        "match": {"distance": round(t["distance"], 3), "n_candidates": t["n_candidates"], "library_size": len(library),
                  "tier": t["tier"], "relaxed": t["relaxed"], "heart_rate_bpm": pair("heart_rate_bpm"),
                  "axis_deg": {**pair("axis_deg"), "diff": num(float(axis_difference(iv["axis_deg"], ti["axis_deg"]))),
                               "matched_to": num(target), "outside_usual_range": axis_moved}},
        "beat": {"fs": OUT_FS, "t0_index": N_PRE, "units": "mV", "leads": list(LEADS),
                 "you": _track(you["wave"], you["unusable"]), "twin": _track(twin["wave"], {})},
        "segments": c["segments"], "differences": c["differences"], "p_wave": p, "notes": notes, "note": NOTE,
        "limits": limits(library.card),
        "attribution": ATTRIBUTION,
    }
