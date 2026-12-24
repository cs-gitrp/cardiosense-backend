"""One watch strip -> what the product shows: beats and their classes, rate, irregularity, noise per segment, the
reason for the watch's label, and the lead-I rhythm reading.

  beats    beats.py: prepare (250 Hz, 0.5-40 Hz) -> detect (our QRS detector) -> classify (beat bundle)
  reason   explain.py (pure rules, each tied to the vendor's published limit)
  rhythm   the lead-presence-aware 12-lead model (ptbxl71-partial) reading lead I alone: its "lead1" test numbers
           (PTB-XL fold 10, lead I only: macro AUC 0.847, AF AUC 0.97) travel with the reading. It reads the
           first 10 s (as calibrated); the AF probability of each further 10 s window is shown beside it.
"""
from __future__ import annotations

import numpy as np

from .. import beats as B
from ..io.ecg import ECGInputError, build
from . import explain as X
from .readers import CLASSIFIED, WatchStrip

DISPLAY_FS = 125.0
RHYTHM_CODES = ("SR", "AFIB", "AFLT", "STACH", "SBRAD", "SARRH", "PVC", "PAC", "BIGU", "TRIGU", "SVARR", "SVTAC",
                "PSVT")
NOISE_FS = 500.0


def _resample(x: np.ndarray, fs: float, to: float) -> np.ndarray:
    from fractions import Fraction

    from scipy.signal import resample_poly

    if abs(fs - to) < 1e-6:
        return np.asarray(x, float)
    fr = Fraction(to / fs).limit_denominator(1000)
    return resample_poly(np.asarray(x, float), fr.numerator, fr.denominator)


def rhythm_reading(strip: WatchStrip, diagnoser) -> dict:
    """The lead-I reading of the partial model, rhythm statements only (with their lead-I test AUCs)."""
    if diagnoser is None:
        return {"status": "unavailable", "reason": "The rhythm model is not loaded on this server."}
    try:
        ecg = build({"I": strip.signal}, strip.fs, f"{strip.vendor}-watch", "mV", derive_limb=False)
        d = diagnoser(ecg)
    except ECGInputError as e:
        return {"status": "refused", "reason": str(e)}
    out = {k: d.get(k) for k in ("status", "model", "reason", "notes", "leads", "quality", "conformal_alpha")}
    out["statements"] = [s for s in d.get("statements", []) if s["code"] in RHYTHM_CODES]
    if d.get("status") in ("ok", "caution") and strip.seconds >= 20:
        windows = []
        step = int(round(10 * strip.fs))
        for a in range(0, len(strip.signal) - step + 1, step):
            try:
                e = build({"I": strip.signal[a:a + step]}, strip.fs, "watch", "mV", derive_limb=False)
                p, _ = diagnoser.probabilities(e)
                codes = [s["code"] for s in diagnoser.bundle["statements"]]
                windows.append({"start_s": a / strip.fs, "afib_probability": float(p[codes.index("AFIB")])})
            except Exception:
                continue
        out["afib_by_10s_window"] = windows
    return out


def analyse_strip(strip: WatchStrip, beat_model: B.BeatClassifier | None, rhythm_model=None) -> dict:
    notes = list(strip.notes)
    x = B.prepare(strip.signal, strip.fs)
    r = B.detect(x)
    if beat_model is not None and len(r):
        labels, p = beat_model.classify(x, r)
    else:
        labels, p = ["N"] * len(r), None
        if beat_model is None:
            notes.append("The beat classifier is not loaded: beats are found but not classified.")
    height = None
    if len(r) >= 3:
        xp = np.pad(x, (B.PRE, B.POST), mode="edge")
        win = xp[r[:, None] + np.arange(B.WIN)[None, :]]
        height = float(np.ptp(np.median(win - np.median(win, axis=1, keepdims=True), axis=0)))
    r_s = r / B.MODEL_FS
    noise = X.segment_noise(_resample(strip.signal, strip.fs, NOISE_FS) - np.median(strip.signal), NOISE_FS)
    why = X.explain(strip.vendor, strip.label, strip.kind, strip.software_version, strip.seconds, r_s, labels, noise,
                    height)
    disp = x[:: int(round(B.MODEL_FS / DISPLAY_FS))]
    beats = [{"t": round(float(t), 3), "class": c} | ({"p": [round(float(v), 3) for v in pp]} if p is not None else {})
             for t, c, pp in zip(r_s, labels, p if p is not None else [None] * len(r))]
    return {
        "file": strip.file, "vendor": strip.vendor, "recorded": strip.recorded, "source": strip.source,
        "watch": {"label": strip.label, "kind": strip.kind, "classified": strip.kind in CLASSIFIED,
                  "software_version": strip.software_version, "device": strip.device},
        "seconds": round(strip.seconds, 2), "fs": strip.fs, "lead": strip.lead,
        "beats": {"list": beats, **why["beats"], "median_beat_mv": height,
                  "classifier": ({"name": beat_model.bundle["name"], "version": beat_model.bundle["version"]}
                                 if beat_model is not None else None)},
        "rate": why["rate"], "irregularity": why["irregularity"], "noise": noise,
        "explanation": {k: why[k] for k in ("applies", "reason", "rule", "source", "source_kind", "rules_fired",
                                            "cannot_check", "summary", "limits_used")},
        "rhythm": rhythm_reading(strip, rhythm_model),
        "display": {"fs": DISPLAY_FS, "units": "mV", "filter": "0.5-40 Hz band-pass",
                    "signal": [round(float(v), 3) for v in disp]},
        "notes": notes,
    }


def analyse_files(files: dict[str, bytes], beat_model=None, rhythm_model=None) -> dict:
    """Every strip in an upload, sorted by date, plus the errors per file."""
    from .readers import read_watch_files

    strips, errors = read_watch_files(files)
    out = []
    for s in strips:
        try:
            out.append(analyse_strip(s, beat_model, rhythm_model))
        except Exception:  # one bad strip never takes the others down
            errors.append({"file": s.file, "error": "This recording could not be analysed."})
    n_inc = sum(1 for s in out if s["explanation"]["applies"])
    n_reason = sum(1 for s in out if s["explanation"]["applies"] and s["explanation"]["reason"])
    from .trends import trends

    return {"strips": out, "errors": errors,
            "summary": {"strips": len(out), "needing_explanation": n_inc, "explained": n_reason,
                        "files_with_errors": len(errors)},
            # the diary across strips: None for a single strip, which is a reading rather than a trend
            "trends": trends(out)}
