"""Explain a watch's "Inconclusive" (or "Unclassified", "Poor recording", rate out of range): pure functions, no models.

Inputs are what the pipeline measured on one strip: beat times and classes (beats.py), the signal (for noise per
segment), the strip's vendor, its own label and app version. Output: the numbers (rate and its range, extra beats,
RR irregularity, noise per segment) and the likely reason for the watch's label, each tied to the published rule it
mirrors. If no rule explains the label, it says so ("we can't tell why") and lists what we cannot check.

RR irregularity, "AF-likeness": RMSSD of successive RR intervals over their mean (nRMSSD) and the turning-point ratio,
after leaving out every RR next to an extra beat (otherwise a few PVCs look like AF). Why these: they are the time-
domain measures of Dash et al. (Ann Biomed Eng 2009, "Automatic real time detection of atrial fibrillation"), built
for short RR series, simple to explain, and nRMSSD > 0.1 is their published cut-off. Not validated by us on 30 s
watch strips: shown as a description of the rhythm, never as an AF call (the lead-I model gives the AF reading).

Vendor rules (as published when this was written, 17 Dec 2026; versions and regions differ, so each rule names its
source and how firm it is):
  Apple   support.apple.com/en-us/120278: sinus rhythm is called between 50 and 100 bpm; AF is checked between 50
          and 120 bpm (ECG app version 1) or 50 and 150 bpm (version 2); outside that, low or high heart rate; in
          version 1, 100-120 bpm without AF is Inconclusive; pacemakers/ICDs, other arrhythmias, and too little
          signal also give Inconclusive; "Poor Recording" (version 2) means it could not be classified.
          4 or more extra beats in a strip giving Inconclusive: user reports (product research, 16 Dec), not Apple.
  Fitbit  support.google.com/fitbit/answer/14236718: no assessment under 50 or over 120 bpm; movement, finger
          placement.
  Samsung samsung.com support (Samsung Health Monitor ECG): Inconclusive under 50 bpm, over 100 bpm without AF, or AF
          over 120 bpm.
  Withings support.withings.com (ScanWatch ECG recordings): Inconclusive under 50 bpm or over 100 bpm without AF;
          ScanWatch 2 (2025 update) has a 100-150 bpm high-rate class and cannot classify above 150 bpm.
  Kardia  research summaries and AliveCor's 510(k) reporting (via Qaly and MobiHealthNews): "Unclassified" mostly from
          recordings under 30 s, rate under 50 or over 100 bpm (newer software: bradycardia 40-50, tachycardia
          100-140), or noise; extra beats reported by users.
"""
from __future__ import annotations

import numpy as np

SEGMENT_SECONDS = 5.0
EXTRA_BEATS_INCONCLUSIVE = 4       # user reports for Apple (product research 16 Dec)
NRMSSD_IRREGULAR = 0.10            # Dash et al. 2009
LOW_SIGNAL_MV = 0.15               # a median beat smaller than this is a weak recording (our choice, stated)
MIN_CLEAN_RR = 8

APPLE_URL = "https://support.apple.com/en-us/120278"
SOURCES = {
    "apple": (APPLE_URL, "published by Apple"),
    "fitbit": ("https://support.google.com/fitbit/answer/14236718", "published by Fitbit (Google)"),
    "samsung": ("https://www.samsung.com/us/apps/samsung-health-monitor/", "published by Samsung"),
    "withings": ("https://support.withings.com/hc/en-us/articles/360009959537", "published by Withings"),
    "kardia": ("https://www.qaly.co/post/what-unclassified-means-on-your-kardiamobile",
               "research summary and AliveCor's FDA filings, not an AliveCor help page"),
    "users": ("plans/product-research-2026-12-16.md", "user reports, not published by the maker"),
}
NEEDS_EXPLAINING = ("inconclusive", "poor_recording", "high_rate", "low_rate", "unclassified", "unknown", "other")


# ------------------------------------------------------------------------------------------------- measurements

def rate_summary(r_s: np.ndarray, usable: np.ndarray | None = None) -> dict:
    """Average rate (60 / mean RR) and its range over 5-beat moving averages, from beat times in seconds.
    usable: per beat, False inside a noisy segment; an RR counts only between two usable neighbours."""
    r_s = np.asarray(r_s, float)
    rr = np.diff(r_s)
    if usable is not None and len(rr):
        u = np.asarray(usable, bool)
        rr = rr[u[:-1] & u[1:]]
    if len(rr) < 2:
        return {"average_bpm": None, "min_bpm": None, "max_bpm": None}
    k = min(5, len(rr))
    moving = np.convolve(rr, np.ones(k) / k, mode="valid")
    return {"average_bpm": float(60 / rr.mean()), "min_bpm": float(60 / moving.max()),
            "max_bpm": float(60 / moving.min())}


def beat_patterns(labels: list[str]) -> dict:
    """Counts, couplets, longest run of extra beats, and bigeminy/trigeminy (at least 3 cycles in a row)."""
    lab = list(labels)
    extra = [l in ("S", "V") for l in lab]
    runs, cur = [], 0
    for e in extra + [False]:
        if e:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0

    def cycles(period):
        best, n = 0, 0
        i = 0
        while i + period <= len(lab):
            w = lab[i:i + period]
            if w[-1] in ("S", "V") and all(x == "N" for x in w[:-1]):
                n += 1
                best = max(best, n)
                i += period
            else:
                n = 0
                i += 1
        return best

    return {"counts": {c: int(sum(1 for l in lab if l == c)) for c in ("N", "S", "V")},
            "early_beats": int(sum(extra)), "couplets": int(sum(1 for r in runs if r == 2)),
            "longest_run": int(max(runs, default=0)), "bigeminy": cycles(2) >= 3, "trigeminy": cycles(3) >= 3}


def rr_irregularity(r_s: np.ndarray, labels: list[str], usable: np.ndarray | None = None) -> dict:
    """nRMSSD and turning-point ratio on the RR intervals not touching an extra beat (nor a beat in noise)."""
    r_s = np.asarray(r_s, float)
    rr = np.diff(r_s)
    ok = np.ones(len(rr), bool)
    if usable is not None and len(rr):
        u = np.asarray(usable, bool)
        ok &= u[:-1] & u[1:]
    for i, l in enumerate(labels):
        if l in ("S", "V"):
            if i - 1 >= 0:
                ok[i - 1] = False
            if i < len(rr):
                ok[i] = False
    clean = rr[ok] if len(rr) else rr
    out = {"clean_rr": int(len(clean)), "left_out_near_extra_beats": int((~ok).sum()) if len(rr) else 0,
           "nrmssd": None, "turning_point_ratio": None,
           "method": "RMSSD / mean RR and turning-point ratio (Dash et al. 2009) on RR intervals not next to an "
                     "extra beat; cut-off 0.10 from that paper, not validated by us on 30 s strips"}
    if len(clean) < MIN_CLEAN_RR:
        out["verdict"] = "not enough regular beats to judge"
        return out
    nrmssd = float(np.sqrt(np.mean(np.diff(clean) ** 2)) / clean.mean())
    tp = sum(1 for a, b, c in zip(clean[:-2], clean[1:-1], clean[2:]) if (b > a and b > c) or (b < a and b < c))
    tpr = tp / max(1, len(clean) - 2)
    out.update(nrmssd=nrmssd, turning_point_ratio=float(tpr))
    if nrmssd > NRMSSD_IRREGULAR:
        # a random series turns at 2/3 of points; a smooth swing (breathing) turns rarely
        out["verdict"] = "irregularly irregular (AF-like)" if tpr > 0.5 else "irregular, in a smooth pattern"
    elif nrmssd > 0.06:
        out["verdict"] = "slightly irregular"
    else:
        out["verdict"] = "regular"
    return out


def segment_noise(x: np.ndarray, fs: float, seconds: float = SEGMENT_SECONDS) -> dict:
    """The quality checks (measure._lead_issues, thresholds validated on PTB-XL at 500 Hz) on each 5 s segment."""
    from scipy.signal import butter, filtfilt

    from ..measure import _lead_issues

    x = np.asarray(x, float)
    hi = butter(2, 40, btype="high", fs=fs) if fs >= 100 else None
    lo = butter(2, 0.5, btype="low", fs=fs)
    step = int(round(seconds * fs))
    segs, noisy = [], 0.0
    for a in range(0, len(x), step):
        seg = x[a:a + step]
        if len(seg) < 2 * fs:
            if segs:  # a short tail joins the previous segment's verdict
                segs[-1]["end_s"] = round(len(x) / fs, 2)
            continue
        issues = _lead_issues(seg - np.median(seg), fs, hi, lo)
        ratio = float(np.std(filtfilt(*hi, seg)) / (np.std(seg) + 1e-9)) if hi is not None else None
        segs.append({"start_s": round(a / fs, 2), "end_s": round(min(len(x), a + step) / fs, 2), "issues": issues,
                     "noise_ratio": ratio})
    for s in segs:
        if [i for i in s["issues"] if i != "baseline wander"]:
            noisy += s["end_s"] - s["start_s"]
    total = len(x) / fs
    frac = noisy / total if total else 0.0
    verdict = "clean" if noisy == 0 else ("mostly noisy" if frac >= 0.5 else "partly noisy")
    return {"segments": segs, "noisy_seconds": round(noisy, 2), "noisy_fraction": frac, "verdict": verdict,
            "checks": "flat line, clipping, implausible amplitude, noise above 40 Hz over 0.5 of the signal, "
                      "baseline wander (warns only); thresholds validated on PTB-XL (quality_eval.py)"}


# ------------------------------------------------------------------------------------------------- the reason

def _limits(vendor: str, version: str | None) -> dict:
    """Rate limits for classification: (low, high for a non-AF rhythm, high for AF) and the published wording."""
    v1 = str(version or "").strip().startswith("1")
    if vendor == "apple":
        return {"low": 50, "high_af": 120 if v1 else 150, "high_sinus": 100, "gap_inconclusive": v1,
                "words": (f"Apple's ECG app (version {'1' if v1 else '2' if version else '2 assumed'}) checks for AFib "
                          f"between 50 and {120 if v1 else 150} bpm and calls sinus rhythm between 50 and 100 bpm")}
    if vendor == "fitbit":
        return {"low": 50, "high_af": 120, "high_sinus": 120, "gap_inconclusive": False,
                "words": "Fitbit's ECG app cannot assess the rhythm under 50 or over 120 bpm"}
    if vendor == "samsung":
        return {"low": 50, "high_af": 120, "high_sinus": 100, "gap_inconclusive": True,
                "words": "Samsung's ECG monitor gives Inconclusive under 50 bpm, over 100 bpm without AFib, "
                         "or with AFib over 120 bpm"}
    if vendor == "withings":
        return {"low": 50, "high_af": 150, "high_sinus": 100, "gap_inconclusive": True,
                "words": "Withings gives Inconclusive under 50 bpm or over 100 bpm without AFib (ScanWatch 2: a "
                         "high-rate class between 100 and 150 bpm, nothing classified over 150 bpm)"}
    if vendor == "kardia":
        return {"low": 50, "high_af": 100, "high_sinus": 100, "gap_inconclusive": True,
                "words": "Kardia's Unclassified results mostly come from rates under 50 or over 100 bpm (newer "
                         "software names 40-50 bradycardia and 100-140 tachycardia instead)"}
    return {"low": 50, "high_af": 120, "high_sinus": 100, "gap_inconclusive": True,
            "words": "most watch ECG apps classify only between about 50 and 100-150 bpm"}


def _rule(rid, vendor, strength, finding, source_key=None):
    url, kind = SOURCES.get(source_key or vendor, (None, "general watch limits (several makers)"))
    return {"id": rid, "vendor": vendor, "strength": strength, "finding": finding, "source": url, "source_kind": kind}


def explain(vendor: str, label: str | None, kind: str, version: str | None, seconds: float, r_s: np.ndarray,
            labels: list[str], noise: dict, beat_height_mv: float | None) -> dict:
    """Why the watch gave this label: the rules that fire, the main reason in plain words, and what we cannot check.

    vendor: apple / fitbit / samsung / withings / kardia / unknown. kind: readers.label_kind(label). r_s: beat times
    (s); labels: N/S/V per beat. noise: segment_noise(). beat_height_mv: the median beat's height (mV)."""
    r_s = np.asarray(r_s, float)
    noisy = [(g["start_s"], g["end_s"]) for g in noise.get("segments", [])
             if [i for i in g["issues"] if i != "baseline wander"]]
    usable = np.array([not any(a <= t < b for a, b in noisy) for t in r_s], bool)
    rate = rate_summary(r_s, usable)  # beats found in noise would make the rate up
    pat = beat_patterns([l for l, u in zip(labels, usable) if u])  # "extra beats" found in noise are not counted
    pat["beats_in_noisy_parts"] = int((~usable).sum())
    irr = rr_irregularity(r_s, labels, usable)
    lim = _limits(vendor, version)
    bpm = rate["average_bpm"]
    af_like = irr.get("verdict") == "irregularly irregular (AF-like)"
    fired = []
    src = vendor if vendor in SOURCES else None
    said = f"The watch said \"{label}\"" if label else "The watch gave no readable label"

    if len(r_s) < 3:
        fired.append(_rule("no_beats", vendor, "explains", "We could not find clear heartbeats in this recording, so "
                           "the watch most likely could not either (poor contact or movement).", src))
    if noise["verdict"] != "clean":
        segs = [f"{s['start_s']:g}-{s['end_s']:g} s" for s in noise["segments"]
                if [i for i in s["issues"] if i != "baseline wander"]]
        fired.append(_rule("noise", vendor, "explains" if noise["noisy_fraction"] >= 0.3 else "may explain",
                           f"Part of the recording is noisy ({', '.join(segs)}): movement, a loose watch or arms not "
                           "resting make the signal hard to classify.", src))
    if bpm is not None:
        if bpm < lim["low"]:
            fired.append(_rule("rate_low", vendor, "explains",
                               f"Your heart rate was about {bpm:.0f} bpm, under {lim['low']} bpm: {lim['words']}.", src))
        elif bpm > lim["high_af"] or (bpm > lim["high_sinus"] and not af_like and lim["gap_inconclusive"]):
            top = lim["high_af"] if bpm > lim["high_af"] else lim["high_sinus"]
            fired.append(_rule("rate_high", vendor, "explains",
                               f"Your heart rate was about {bpm:.0f} bpm, over {top} bpm: {lim['words']}.", src))
        elif vendor == "apple" and bpm > lim["high_sinus"] and not af_like:
            fired.append(_rule("rate_above_sinus_range", vendor, "may explain",
                               f"Your heart rate was about {bpm:.0f} bpm. Apple calls sinus rhythm only between 50 and "
                               "100 bpm, so a regular rhythm above 100 bpm may not get a sinus result.", src))
    n_extra = pat["early_beats"]
    if n_extra >= EXTRA_BEATS_INCONCLUSIVE:
        kinds = []
        if pat["counts"]["V"]:
            kinds.append(f"{pat['counts']['V']} from the lower chambers (PVCs)")
        if pat["counts"]["S"]:
            kinds.append(f"{pat['counts']['S']} from the upper chambers (PACs)")
        fired.append(_rule("extra_beats", vendor, "explains",
                           f"We found {n_extra} early (extra) beats in {seconds:.0f} s: {' and '.join(kinds)}. Extra "
                           f"beats make the rhythm irregular; people report {EXTRA_BEATS_INCONCLUSIVE} or more in a "
                           "strip giving Inconclusive, and Apple lists other arrhythmias the app is not designed to "
                           "recognise.", "users"))
    elif n_extra:
        fired.append(_rule("few_extra_beats", vendor, "may explain",
                           f"We found {n_extra} early (extra) beat{'s' if n_extra > 1 else ''}; fewer than the "
                           f"{EXTRA_BEATS_INCONCLUSIVE} people report giving Inconclusive, so {'they' if n_extra > 1 else 'it'}"
                           " may or may not explain it.", "users"))
    if af_like and bpm is not None and lim["low"] <= bpm <= lim["high_af"] and kind != "af":
        fired.append(_rule("irregular", vendor, "may explain",
                           f"The beat-to-beat rhythm was irregular (nRMSSD {irr['nrmssd']:.2f}, over the 0.10 cut-off) "
                           "without enough extra beats to account for it: an irregular rhythm the watch did not "
                           "label AFib. See the rhythm reading below, and a doctor if it repeats.", src))
    if beat_height_mv is not None and beat_height_mv < LOW_SIGNAL_MV and len(r_s) >= 3:
        fired.append(_rule("low_signal", vendor, "may explain",
                           f"The heartbeats are small on this recording (about {beat_height_mv:.2f} mV): some people's "
                           "wrist recordings carry too little signal to classify.", src))
    if seconds < 29.5 and vendor in ("kardia", "apple", "unknown"):
        fired.append(_rule("short", vendor, "explains", f"The recording is {seconds:.0f} s long; these apps need a "
                           "full 30 s recording to classify.", src))

    # agreement with a rate label: the watch's own rate label is itself the reason; say whether we see it too
    if kind in ("high_rate", "low_rate") and bpm is not None:
        ok = (bpm > lim["high_sinus"]) if kind == "high_rate" else (bpm < lim["low"] + 2)
        if not ok:
            fired.append(_rule("rate_label_disagrees", vendor, "may explain",
                               f"The watch reported a {'high' if kind == 'high_rate' else 'low'} heart rate, but we "
                               f"measured about {bpm:.0f} bpm: the watch may have counted extra beats or noise, or "
                               "measured a different part.", src))

    priority = ["no_beats", "short", "noise", "rate_low", "rate_high", "extra_beats", "rate_above_sinus_range",
                "irregular", "low_signal", "few_extra_beats", "rate_label_disagrees"]
    fired.sort(key=lambda f: (f["strength"] != "explains", priority.index(f["id"])))
    cannot = ["a pacemaker or implantable defibrillator (Apple lists both as causes)",
              "rhythm problems the watch app is not designed to recognise, beyond extra beats",
              "how the watch's own algorithm weighed the signal (it is not published)",
              "every atrial extra beat: our beat classifier finds about 1 in 5 of them on MIT-BIH and 2 in 3 on "
              "INCART lead I (FINDINGS, 17 Dec 2026), so a count of zero does not rule them out"]
    applies = kind in NEEDS_EXPLAINING
    if applies:
        if fired:
            main = fired[0]
            reason = main["finding"]
            summary = f"{said}. Most likely reason: {reason}"
        else:
            main = None
            reason = None
            summary = (f"{said}. We can't tell why: the heart rate ({bpm:.0f} bpm) was within the watch's range, "
                       "we found no extra beats, and the signal looked clean." if bpm is not None else
                       f"{said}. We can't tell why.")
    else:
        main, reason = None, None
        extra = f" We also found {n_extra} early beat{'s' if n_extra != 1 else ''}." if n_extra else ""
        summary = f"{said}: the watch classified this recording, so there is no inconclusive result to explain.{extra}"
    return {"applies": applies, "reason": reason, "rule": main["id"] if main else None,
            "source": main["source"] if main else None, "source_kind": main["source_kind"] if main else None,
            "rules_fired": fired, "cannot_check": cannot, "summary": summary, "limits_used": lim["words"],
            "rate": rate, "beats": pat, "irregularity": irr}
