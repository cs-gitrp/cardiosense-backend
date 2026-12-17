"""Failure gallery (feature 31): the served model's fold-10 misreads, per statement, chosen by rule, never by hand.

PRE-REGISTERED 17 Dec 2026, before any reading existed:

* Records: PTB-XL fold 10 read through the served path (extract.py). Misreads are judged on the calls the product
  shows ("likely" / "unlikely" / "can't tell", conformal, default fit); refused readings have no calls and are only
  counted.
* Per statement (all 71; one with no fold-10 positives says so):
  - missed: labelled, called "unlikely"; most confident first (lowest probability).
  - false_alarms: not labelled, called "likely"; most confident first (highest probability).
  - cant_tell_positives: labelled, called "can't tell"; lowest probability first.
  The first 12 of each list are shown, with every count.
* Each case: ecg_id, age, sex, all its PTB-XL statements with the cardiologist's likelihood, our probability, the
  cut-off and call of the bundle that read it, the quality verdict and problems, routing, and reasons.
* Reasons (all that apply are listed; the first in this order is the primary one):
  1. poor_quality: our quality check said other than "good", or PTB-XL's annotators noted drift, noise, bursts or
     electrode problems on the record.
  2. label_uncertain: for a labelled statement, its likelihood is graded below 100 (1-99; 0 means not graded); or
     the record's report was never validated by a person (validated_by_human false).
  3. related_label: the record carries another statement of the same diagnostic subclass (PTB-XL scp_statements),
     so the model may be reading a neighbour of the labelled finding.
  4. near_cutoff: |logit(p) - logit(cut-off)| <= 1 (p within a factor e in odds of the cut-off).
  5. rare: fewer than 50 positives in the training folds (1-8).
  6. unexplained: none of the above.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import stats

SHOW = 12
RARE = 50
NEAR_LOGIT = 1.0
REASONS = ("poor_quality", "label_uncertain", "related_label", "near_cutoff", "rare", "unexplained")


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def reasons_for(*, positive: bool, verdict: str | None, noted_noise: bool, likelihood: float, validated: bool,
                related: bool, p: float, cutoff: float | None, train_positives: int) -> list[str]:
    """Every reason that applies to one misread, in the pre-registered order."""
    out = []
    if (verdict is not None and verdict != "good") or noted_noise:
        out.append("poor_quality")
    graded_low = positive and np.isfinite(likelihood) and 0 < likelihood < 100
    if graded_low or not validated:
        out.append("label_uncertain")
    if related:
        out.append("related_label")
    if cutoff is not None and np.isfinite(cutoff) and abs(_logit(p) - _logit(cutoff)) <= NEAR_LOGIT:
        out.append("near_cutoff")
    if train_positives < RARE:
        out.append("rare")
    return out or ["unexplained"]


def subclass_siblings(scp, codes: list[str]) -> dict[str, set[str]]:
    """For each statement, the other statements sharing its PTB-XL diagnostic subclass."""
    sub = {c: scp.loc[c, "diagnostic_subclass"] for c in codes if c in scp.index}
    sub = {c: s for c, s in sub.items() if isinstance(s, str)}
    return {c: {d for d, s2 in sub.items() if s2 == s and d != c} for c, s in sub.items()}


def analyse(codes: list[str], names: dict, y: np.ndarray, p: np.ndarray, calls: np.ndarray, thr: np.ndarray,
            cases: list[dict], likelihood: np.ndarray, train_positives: np.ndarray, siblings: dict,
            show: int = SHOW) -> list[dict]:
    """cases[i]: the per-record facts (ecg_id, age, sex, labels, verdict, problems, bundle, routed_mV, noted_noise,
    validated_by_human, status). Arrays are aligned with cases."""
    answered = np.array([c["status"] != "refused" for c in cases])
    out = []
    for j, code in enumerate(codes):
        yj, pj, cj = y[:, j].astype(bool), p[:, j], calls[:, j]
        has_calls = bool((cj[answered] >= -1).any())
        lists = {
            "missed": (yj & answered & (cj == 0), np.argsort(pj, kind="stable")),
            "false_alarms": (~yj & answered & (cj == 1), np.argsort(-pj, kind="stable")),
            "cant_tell_positives": (yj & answered & (cj == -1), np.argsort(pj, kind="stable")),
        }
        entry = {"code": code, "name": names.get(code, code), "train_positives": int(train_positives[j]),
                 "n": int(len(y)), "answered": int(answered.sum()), "refused": int((~answered).sum()),
                 "positives": int(yj.sum()), "positives_answered": int((yj & answered).sum()),
                 "negatives_answered": int((~yj & answered).sum()), "has_calls": has_calls,
                 "no_test_positives": bool(yj.sum() == 0), "counts": {}, "cases": {}, "reason_counts": {}}
        for name, (mask, order) in lists.items():
            idx = [i for i in order if mask[i]]
            entry["counts"][name] = len(idx)
            rc = {r: 0 for r in REASONS}
            shown = []
            for k, i in enumerate(idx):
                c = cases[i]
                cut = None if np.isnan(thr[i, j]) else float(thr[i, j])
                rs = reasons_for(positive=bool(yj[i]), verdict=c.get("verdict"), noted_noise=bool(c["noted_noise"]),
                                 likelihood=float(likelihood[i, j]), validated=bool(c["validated_by_human"]),
                                 related=bool(siblings.get(code, set()) & set(c["labels"])), p=float(pj[i]),
                                 cutoff=cut, train_positives=int(train_positives[j]))
                rc[rs[0]] += 1
                if k < show:
                    shown.append({"ecg_id": int(c["ecg_id"]), "age": c["age"], "sex": c["sex"],
                                  "labels": c["labels"], "p": stats.r4(pj[i]), "cutoff": stats.r4(cut),
                                  "call": {1: "likely", 0: "unlikely", -1: "can't tell"}[int(cj[i])],
                                  "quality": {"verdict": c.get("verdict"), "problems": c.get("problems") or {}},
                                  "bundle": c.get("bundle"), "routed_mV": stats.r4(c.get("routed_mV")),
                                  "reason": rs[0], "reasons": rs})
            entry["cases"][name] = shown
            entry["reason_counts"][name] = rc
        pa, na = entry["positives_answered"], entry["negatives_answered"]
        entry["rates"] = {"missed_per_positive": stats.r4(entry["counts"]["missed"] / pa) if pa else None,
                          "false_alarms_per_1000_negatives": stats.r4(1000 * entry["counts"]["false_alarms"] / na)
                          if na else None,
                          "cant_tell_per_positive": stats.r4(entry["counts"]["cant_tell_positives"] / pa) if pa else None}
        out.append(entry)
    return out


def build(meta_root, extract_dir, bundle_dir, out: str | Path | None = None) -> dict:
    from . import labels as L
    from .build import bundle_info, records
    from .subgroups import bundle_thresholds, load_readings, record_thresholds

    info = bundle_info(bundle_dir)
    codes = info["codes"]
    r, side = load_readings(extract_dir)
    rec = records(meta_root, codes, r["ecg_id"])
    meta, _ = L.load_meta(meta_root)
    f10 = np.flatnonzero(rec["fold"] == 10)
    thr = record_thresholds(side, bundle_thresholds(bundle_dir))
    cases = []
    for i in f10:
        sc = meta.loc[int(rec["ecg_id"][i]), "scp_codes"]
        age = rec["age"][i]
        cases.append({"ecg_id": int(rec["ecg_id"][i]), "age": None if not np.isfinite(age) else
                      (">89" if age >= L.PTBXL_OLD_AGE else int(age)), "sex": rec["sex"][i],
                      "labels": {c: float(v) for c, v in sc.items() if c in codes},
                      "verdict": side[i]["verdict"], "problems": side[i]["problems"], "bundle": side[i]["bundle"],
                      "routed_mV": side[i]["routed_mV"], "status": side[i]["status"],
                      "noted_noise": bool(rec["noted_noise"][i]), "validated_by_human": bool(rec["validated_by_human"][i])})
    st = analyse(codes, info["names"], rec["y"][f10], r["p"][f10], r["calls"][f10], thr[f10], cases,
                 rec["likelihood"][f10], rec["train_positives"], subclass_siblings(rec["scp"], codes))
    report = {"dataset": "PTB-XL 1.0.3 fold 10, read through the served path",
              "calls": "conformal calls of the bundle that read each record (default fit: miss 0.1, wrong-likely 0.005)",
              "show": SHOW, "reasons": list(REASONS), "rare_below_train_positives": RARE, "near_cutoff_logit": NEAR_LOGIT,
              "country": "PTB-XL is from one country (Germany)",
              "preregistration": "ml/cardiosense_ml/evidence/failures.py docstring (17 Dec 2026)",
              "statements": {e["code"]: e for e in st}}
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=1))
    return report
