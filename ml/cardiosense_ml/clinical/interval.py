"""A range around the Risk Lab's percentage, and the pre-registered test of whether it deserves to be shown.

PRE-REGISTRATION (written 23 Dec 2026, before any interval was computed or measured; not changed afterwards)
===========================================================================================================

Why
  The lab shows one number, "your risk is 34%". The lab's own results already say the largest uncertainty is not
  sampling noise: at a hospital the model has never seen, its AUC drops (clinical_lab.json, loho vs cv). A person
  reading 34% has no way to see that. A range would say it, but only if the range is about the right thing and is
  tested, not asserted.

Question
  Can a range be put on the served percentage that covers what the model would have said if it had never seen a
  patient like this one - meaning, in the only form we can measure, never seen their hospital?

The model is fixed
  points__none, 6 core features, trained on all 918 rows (clinical_lab.json "final_model"). Nothing here changes the
  number the lab serves. The interval is added beside it or not at all.

Two candidates (both computed from models that saw the patient's own hospital, so neither can see its own answer)
  S "sampling": refit the points model on B = 400 bootstrap resamples of the 918 training rows (seed 42, stratified by
    hospital x outcome). The interval is the 5th to 95th percentile of this patient's predicted probability.
  H "hospital": refit the model four times, each time leaving one hospital out. For a patient at hospital h the
    interval spans the predictions of the three refits that DID see h, stretched to the nearest 0.01.
    At serving time nobody knows which hospital a person resembles, so the served interval spans all four refits:
    that is wider than the one tested here, which makes the test conservative rather than flattering.

How they are tested (once, on all 918 patients, each against the model that never saw their hospital -
  results/clinical/loho_predictions.csv, column points__none)
  PRIMARY, "covers an unseen hospital": the share of patients whose interval contains the prediction the
    leave-their-hospital-out model gives. A 90% interval should contain it for at least 90% of patients.
  SECONDARY, reported beside it, not a target: the median width of the interval, and the share of patients whose
    interval is wider than 0.30.

Ship rule, fixed here
  An interval is shown only if, for that candidate, coverage >= 0.90 AND median width <= 0.35. If both candidates
  pass, the narrower median width ships. If neither passes, NO interval ships and the lab keeps showing the single
  number with the words it already has - a range we cannot stand behind is worse than none, because it would look
  like precision we do not have.
  A wide interval that passes is not a failure: it is the honest answer, and the page must then say in words that the
  number is a guess with a wide range rather than printing 34% as if it were a measurement.

What this cannot do
  Coverage here is coverage of another model's prediction, not of the person's true risk. Nothing in this dataset can
  measure that for an individual: the outcome is one angiogram in the 1980s, in four hospitals of referred patients.
  So the range says "how much this estimate moves when the data behind it changes", never "your risk is between".
  That distinction belongs in the words on the page.

RESULT (23 Dec 2026, measured once, results/clinical/score_interval.json, code 7fd41d9)
  NEITHER CANDIDATE PASSES, SO NO RANGE IS SHOWN. The lab keeps serving one number.

  | candidate | covers an unseen hospital | median width | passes |
  | --- | --- | --- | --- |
  | S, bootstrap over training rows | 0.756 | 0.137 | no (bar 0.90) |
  | H, span of the refits that saw the hospital | 0.462 | 0.080 | no (bar 0.90) |

  Both are far too narrow, and H - the one built to capture hospital uncertainty - is the worse of the two. The reason
  is visible once stated: the three refits that saw a patient's own hospital share three quarters of their data, so
  they agree closely and their span is tiny (0.08). The movement we were trying to measure comes from REMOVING the
  hospital, which is exactly the thing an interval computed without removing it cannot see.

  So the honest reading is not "the range needs widening" but "neither method measures the uncertainty that matters".
  Widening either one until it covered 90% would be choosing a number after seeing the answer, which the rule above
  exists to forbid. Not pre-registered and therefore not acted on, only noted for whoever picks this up: any future
  candidate has to be built from models that have NOT seen a patient like this one, not from resamples of data that has.

"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

B = 400
SEED = 42
LOW, HIGH = 5.0, 95.0
COVERAGE_BAR = 0.90
WIDTH_BAR = 0.35
WIDE = 0.30


def _fit(X: pd.DataFrame, y: np.ndarray):
    """The shipped configuration (points, no calibration), refit on the rows given."""
    from .models import make_model

    return make_model("points").fit(X, y)


def bootstrap_intervals(X: pd.DataFrame, y: np.ndarray, hospital: np.ndarray, b: int = B,
                        seed: int = SEED) -> np.ndarray:
    """Candidate S: [n, 2], the 5th-95th percentile of each row's prediction over b refits on resamples stratified by
    hospital x outcome."""
    rng = np.random.default_rng(seed)
    key = pd.Series([f"{h}|{v}" for h, v in zip(hospital, y)])
    groups = [np.asarray(ix) for ix in key.groupby(key).indices.values()]
    boot = np.empty((b, len(X)), float)
    for i in range(b):
        take = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        boot[i] = _fit(X.iloc[take], y[take]).predict_proba(X)[:, 1]
    return np.percentile(boot, [LOW, HIGH], axis=0).T


def hospital_intervals(X: pd.DataFrame, y: np.ndarray, hospital: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Candidate H: (tested, served).

    tested [n, 2] spans only the refits that DID see this row's hospital - three of the four - so no row's interval
    can see the answer it is tested against. served [n, 2] spans all four, which is what a visitor would get, since
    nobody knows which hospital a person resembles; it is the wider of the two.
    """
    names = sorted(set(hospital))
    stack = np.stack([_fit(X[hospital != h], y[hospital != h]).predict_proba(X)[:, 1] for h in names])
    seen = np.array([[h != left for left in names] for h in hospital])
    lo = np.array([stack[s, i].min() for i, s in enumerate(seen)])
    hi = np.array([stack[s, i].max() for i, s in enumerate(seen)])
    return (_round(lo, hi), _round(stack.min(0), stack.max(0)))


def _round(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.stack([np.floor(lo * 100) / 100, np.ceil(hi * 100) / 100], axis=1)


def _score(interval: np.ndarray, unseen: np.ndarray) -> dict:
    lo, hi = interval[:, 0], interval[:, 1]
    width = hi - lo
    covers = (unseen >= lo) & (unseen <= hi)
    return {"n": int(len(unseen)), "coverage": round(float(covers.mean()), 4),
            "median_width": round(float(np.median(width)), 4),
            "share_wider_than_0.30": round(float((width > WIDE).mean()), 4),
            "passes": bool(covers.mean() >= COVERAGE_BAR and np.median(width) <= WIDTH_BAR)}


def run(data_dir: str | Path, out: str | Path) -> dict:
    """Measure both candidates once against the leave-one-hospital-out predictions, and write score_interval.json."""
    from .. import results
    from .data import FEATURES, load

    df, _ = load(data_dir)
    X, y, hospital = df[FEATURES], df.y.to_numpy(), df.hospital.to_numpy()
    loho = pd.read_csv(Path(out) / "loho_predictions.csv")
    if len(loho) != len(df):
        raise SystemExit(f"loho_predictions.csv has {len(loho)} rows, the data has {len(df)}")
    if list(loho["hospital"]) != list(hospital):
        raise SystemExit("loho_predictions.csv is not in the same order as the data")
    unseen = loho["points__none"].to_numpy(float)

    tested_H, served_H = hospital_intervals(X, y, hospital)
    cand = {"S": _score(bootstrap_intervals(X, y, hospital), unseen), "H": _score(tested_H, unseen)}
    cand["H"]["served_median_width"] = round(float(np.median(served_H[:, 1] - served_H[:, 0])), 4)
    passed = {k: v for k, v in cand.items() if v["passes"]}
    ships = min(passed, key=lambda k: passed[k]["median_width"]) if passed else None

    payload = results.stamp({
        "name": "clinical_score_interval",
        "what": "A range around the Risk Lab's percentage, tested against what a model that never saw this patient's "
                "hospital predicts. Pre-registered in cardiosense_ml/clinical/interval.py before it was computed.",
        "model": "points__none, 6 core features, all 918 rows - unchanged by this",
        "bootstraps": B, "seed": SEED, "interval": f"{LOW:.0f}th to {HIGH:.0f}th percentile",
        "bars": {"coverage": COVERAGE_BAR, "median_width": WIDTH_BAR},
        "candidates": cand,
        "ships": ships,
        "measures": "coverage of the prediction a model that never saw this patient's hospital gives, not of their "
                    "true risk: no dataset of four 1980s referral hospitals can measure that for one person",
    })
    Path(out, "score_interval.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload
