"""Saying "can't tell" with a guarantee: class-conditional (Mondrian) split conformal prediction per statement.

For each statement, separately for records that have it and records that don't (fold 9, validation):
  positives' score = 1 - p, negatives' score = p, and q = the ceil((n + 1)(1 - alpha))-th smallest score.
For a new record with calibrated probability p, the statement's prediction set holds
  "present" if 1 - p <= q_pos, and "absent" if p <= q_neg.
One label in the set gives a call; both give "can't tell". An empty set (neither label conforms, which happens for
about alpha of records even when the two classes separate perfectly) gets the label it misses by less, measured as
the score's excess over that label's q. Filling an empty set only adds labels, so the guarantee below still holds.

Guarantee (exchangeability of validation and new records): among records that truly have the statement, the set
contains "present" with probability >= 1 - alpha; among records that do not, it contains "absent" with probability
>= 1 - alpha. So a confident "absent" is wrong for at most alpha of true positives, and a confident "present" for at
most alpha of true negatives, for each statement separately, however rare it is. Classes with too few validation
records for the requested alpha (n < 1/alpha - 1) get q = inf: that label is always kept, so the model never rules
it out. That is the honest answer when there was too little evidence to calibrate.

Reference: Vovk et al., Algorithmic Learning in a Random World (2005), ch. 4 (Mondrian conformal predictors);
Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction (2021).
"""
from __future__ import annotations

import math

import numpy as np

PRESENT, ABSENT, UNSURE = 1, 0, -1


def _quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def fit(p_val: np.ndarray, y_val: np.ndarray, alpha: float | np.ndarray, alpha_neg: float | np.ndarray | None = None) -> dict:
    """p_val, y_val: [n, labels]. alpha: one value or one per label. Returns q_pos, q_neg per label.

    alpha bounds the "present" label's miss rate among true positives (a wrong "unlikely"); alpha_neg, if given,
    bounds the "absent" label's miss rate among true negatives (a wrong "likely") separately. With many statements
    per record the second must be much smaller: summed over statements it bounds the expected number of wrong
    "likely" calls per record (FINDINGS, 14 Dec 2026).
    """
    p_val, y_val = np.asarray(p_val, float), np.asarray(y_val).astype(bool)
    a = np.broadcast_to(np.asarray(alpha, float), (p_val.shape[1],))
    an = a if alpha_neg is None else np.broadcast_to(np.asarray(alpha_neg, float), (p_val.shape[1],))
    if not ((a > 0) & (a < 1) & (an > 0) & (an < 1)).all():
        raise ValueError("alpha must be between 0 and 1")
    q_pos = [_quantile(1 - p_val[y_val[:, j], j], a[j]) for j in range(p_val.shape[1])]
    q_neg = [_quantile(p_val[~y_val[:, j], j], an[j]) for j in range(p_val.shape[1])]
    return {"alpha": a.tolist(), "alpha_neg": an.tolist(), "q_pos": q_pos, "q_neg": q_neg,
            "n_pos": y_val.sum(0).astype(int).tolist(), "n_neg": (~y_val).sum(0).astype(int).tolist()}


def record_report(p: np.ndarray, y: np.ndarray, cal: dict) -> dict:
    """What a reader sees per record, averaged: wrong and right "likely" calls, missed findings, can't tell."""
    c, y = predict(p, cal), np.asarray(y).astype(bool)
    return {"wrong_likely_per_record": float(((c == PRESENT) & ~y).sum(1).mean()),
            "right_likely_per_record": float(((c == PRESENT) & y).sum(1).mean()),
            "missed_per_record": float(((c == ABSENT) & y).sum(1).mean()),
            "cant_tell_per_record": float((c == UNSURE).sum(1).mean()),
            "true_statements_per_record": float(y.sum(1).mean()),
            "records_with_a_wrong_likely": float((((c == PRESENT) & ~y).sum(1) > 0).mean())}


def _q(values) -> np.ndarray:
    """q values as floats; None (how JSON stores an infinite q) means infinity."""
    return np.array([math.inf if v is None else v for v in values], float)


def to_json(cal: dict) -> dict:
    """The fit with infinite q stored as None, so the file stays strict JSON."""
    return {**cal, **{k: [None if math.isinf(v) else v for v in cal[k]] for k in ("q_pos", "q_neg")}}


def sets(p: np.ndarray, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Whether each record's prediction set holds "present" and whether it holds "absent"."""
    p = np.asarray(p, float)
    return (1 - p) <= _q(cal["q_pos"]), p <= _q(cal["q_neg"])


def predict(p: np.ndarray, cal: dict) -> np.ndarray:
    """p: [n, labels] calibrated probabilities -> calls (PRESENT / ABSENT / UNSURE), same shape."""
    p = np.asarray(p, float)
    keep_pos, keep_neg = sets(p, cal)
    out = np.full(keep_pos.shape, UNSURE, np.int8)
    out[keep_pos & ~keep_neg] = PRESENT
    out[keep_neg & ~keep_pos] = ABSENT
    empty = ~keep_pos & ~keep_neg  # q is finite for both labels here, else that label would have been kept
    with np.errstate(invalid="ignore"):
        miss_pos = (1 - p) - _q(cal["q_pos"])
        miss_neg = p - _q(cal["q_neg"])
    out[empty & (miss_pos < miss_neg)] = PRESENT
    out[empty & (miss_neg < miss_pos)] = ABSENT
    return out


def spoken(p: np.ndarray, calls: np.ndarray) -> np.ndarray:
    """The calls as the product says them: never "unlikely" when the model's own probability is above one half.

    alpha lets 10% of true findings be called "absent". For a finding most ECGs have (sinus rhythm: 76%), that 10% sits
    at high probabilities, so the cut-off does too, and "unlikely" was said at up to 78%. Such a call contradicts the
    number beside it, so it becomes "can't tell". One half is the meaning of the word, not a tuned number (rule written
    19 Dec 2026, checked on fold 9). It can only remove wrong "unlikely" calls, so every guarantee above still holds.
    A "likely" at a low probability is worded by how often the finding's calls were right (evidence/calls.py).
    """
    return np.where((calls == ABSENT) & (np.asarray(p, float) > 0.5), UNSURE, calls).astype(np.int8)


def report(p: np.ndarray, y: np.ndarray, cal: dict) -> list[dict]:
    """Per label on held-out records: coverage in each class, how often it says "can't tell", and how often its
    confident calls are right."""
    y = np.asarray(y).astype(bool)
    c = predict(p, cal)
    keep_pos, keep_neg = sets(p, cal)
    rows = []
    for j in range(y.shape[1]):
        yj, cj = y[:, j], c[:, j]
        pos, neg = yj.sum(), (~yj).sum()
        decided = cj != UNSURE
        rows.append({
            "positives": int(pos), "negatives": int(neg),
            # coverage of the conformal sets themselves (the guarantee); filling empty sets can only raise it
            "coverage_pos": float(keep_pos[yj, j].mean()) if pos else None,
            "coverage_neg": float(keep_neg[~yj, j].mean()) if neg else None,
            "empty_sets": int((~keep_pos[:, j] & ~keep_neg[:, j]).sum()),
            "unsure_rate": float((~decided).mean()),
            "unsure_rate_pos": float((cj[yj] == UNSURE).mean()) if pos else None,
            "decided_accuracy": float((cj[decided] == yj[decided]).mean()) if decided.any() else None,
            "present_calls": int((cj == PRESENT).sum()), "absent_calls": int((cj == ABSENT).sum()),
        })
    return rows


def sweep(run_dirs: list, out: str, alphas=(0.01, 0.02, 0.05, 0.1, 0.2)) -> dict:
    """How often each statement says "can't tell" at each alpha, and whether the guarantee held, on PTB-XL test
    fold 10 (calibration and conformal fit on fold 9). Writes results/conformal_<task>.json and a figure."""
    import json
    from pathlib import Path

    from . import plots, results
    from .evaluate import calibrators

    run_dirs = [Path(d) for d in run_dirs]
    z = [np.load(d / "predictions.npz") for d in run_dirs]
    classes = [str(c) for c in z[0]["classes"]]
    for q in z[1:]:
        if not (np.array_equal(q["val_ids"], z[0]["val_ids"]) and np.array_equal(q["test_ids"], z[0]["test_ids"])):
            raise ValueError("runs disagree on the records")
    vz, tz = (np.mean([q[k] for q in z], 0) for k in ("val_logits", "test_logits"))
    vy, ty = z[0]["val_y"].astype(bool), z[0]["test_y"].astype(bool)
    cal, _ = calibrators(vz, vy)
    vp, tp = cal["temperature_per_label"](vz), cal["temperature_per_label"](tz)
    task = json.loads((run_dirs[0] / "summary.json").read_text())["config"]["task"]
    rows = []
    for a in alphas:
        c = fit(vp, vy, a)
        for cls, r in zip(classes, report(tp, ty, c)):
            rows.append({"alpha": a, "statement": cls, **r})
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for cls in classes:
        rs = [r for r in rows if r["statement"] == cls]
        ax[0].plot([r["alpha"] for r in rs], [r["unsure_rate"] for r in rs], "o-", label=cls)
        ax[1].plot([r["alpha"] for r in rs], [min(r["coverage_pos"] or 1, r["coverage_neg"] or 1) for r in rs], "o-")
    ax[1].plot(alphas, [1 - a for a in alphas], "k--", lw=0.8, label="1 - alpha (guarantee)")
    ax[0].set(xscale="log", xlabel="alpha (allowed error rate per class)", ylabel="share of records: can't tell",
              title="How often it declines")
    ax[1].set(xscale="log", xlabel="alpha", ylabel="lower of the two class coverages", title="Guarantee on test fold")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    plots._save(fig, Path(out) / "figures" / "conformal", f"conformal_{task}")
    rep = {"task": task, "runs": [d.name for d in run_dirs], "calibration": "temperature_per_label (fold 9)",
           "conformal_fit": "PTB-XL fold 9", "evaluated_on": "PTB-XL fold 10", "rows": rows}
    results.write(Path(out), f"conformal_{task}", rep)
    return rep
