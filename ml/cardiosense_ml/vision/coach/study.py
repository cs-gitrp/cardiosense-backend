"""The camera coach's pre-registered analysis (rules: docstring of ml/kaggle/job_coach_train.py). Pure numpy/scipy.

A table row is one picture: `pred` (the coach's page score, dB), `true` (the digitiser's real page SNR, dB), `source`,
`capture`, `record` (the ECG; pictures of one ECG are not independent, so every bootstrap resamples ECGs).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

USABLE_DB = 6.0           # a picture is "usable" when its true page SNR reaches this
N_BOOT = 2000
MIN_GROUP = 10            # accepted and rejected pictures needed to compare them
USEFUL_RHO = 0.4
SOURCES = ("D0", "D1", "D2", "PM")


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def choose_threshold(groups: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """The capture threshold: the cut on `pred` with the best Youden's J (sensitivity + specificity - 1) for
    true >= USABLE_DB, each group (pred, true) weighing the same in total; the lowest cut on a tie; rounded to 0.1."""
    p = np.concatenate([g[0] for g in groups])
    y = np.concatenate([np.asarray(g[1]) >= USABLE_DB for g in groups])
    w = np.concatenate([np.full(len(g[0]), 1 / len(g[0])) for g in groups])
    if y.all() or not y.any():
        raise ValueError("validation pictures are all usable or all unusable: no threshold can be chosen")
    u = np.unique(p)
    cuts = (u[1:] + u[:-1]) / 2
    order = np.argsort(p)
    ps, pos, neg = p[order], (w * y)[order], (w * ~y)[order]
    cp, cn = np.r_[0, np.cumsum(pos)], np.r_[0, np.cumsum(neg)]
    i = np.searchsorted(ps, cuts)
    sens, spec = 1 - cp[i] / cp[-1], cn[i] / cn[-1]
    j = sens + spec - 1
    k = int(np.argmax(j))
    return {"threshold": round(float(cuts[k]), 1), "youden_j": float(j[k]), "sensitivity": float(sens[k]),
            "specificity": float(spec[k]), "usable_db": USABLE_DB}


def _clusters(record) -> list[np.ndarray]:
    record = np.asarray(record)
    order = np.argsort(record, kind="stable")
    _, start = np.unique(record[order], return_index=True)
    return np.split(order, start[1:])


def _ci(v) -> list[float] | None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) >= N_BOOT // 2 else None


def tracking(pred, true, record, seed: int = 0) -> dict:
    """Spearman of predicted against real page SNR, 95% interval by resampling ECGs."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    cl = _clusters(record)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOT):
        i = np.concatenate([cl[k] for k in rng.integers(0, len(cl), len(cl))])
        boot.append(spearman(pred[i], true[i]))
    ci = _ci(boot)
    return {"n": int(len(pred)), "n_ecgs": len(cl), "spearman": spearman(pred, true), "ci95": ci,
            "mae_db": float(np.mean(np.abs(pred - np.clip(true, -5, 25)))),
            "passes": bool(ci is not None and ci[0] > 0)}


def acceptance(pred, true, record, threshold: float, seed: int = 0) -> dict:
    """Median real SNR of accepted minus rejected pictures (primary, ECGs resampled), and the paired version: within
    each ECG that has both, median accepted minus median rejected, averaged over ECGs."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    acc = pred >= threshold
    cl = _clusters(record)
    out = {"threshold": threshold, "n_accepted": int(acc.sum()), "n_rejected": int((~acc).sum()),
           "median_accepted": float(np.median(true[acc])) if acc.any() else None,
           "median_rejected": float(np.median(true[~acc])) if (~acc).any() else None,
           "usable_accepted": float(np.mean(true[acc] >= USABLE_DB)) if acc.any() else None,
           "usable_rejected": float(np.mean(true[~acc] >= USABLE_DB)) if (~acc).any() else None}
    out["testable"] = bool(min(acc.sum(), (~acc).sum()) >= MIN_GROUP)
    if not out["testable"]:
        return out | {"difference": None, "ci95": None, "paired": None, "passes": False}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOT):
        i = np.concatenate([cl[k] for k in rng.integers(0, len(cl), len(cl))])
        a = acc[i]
        boot.append(np.median(true[i][a]) - np.median(true[i][~a]) if a.any() and (~a).any() else np.nan)
    out["difference"] = out["median_accepted"] - out["median_rejected"]
    out["ci95"] = _ci(boot)
    d = np.array([np.median(true[c][acc[c]]) - np.median(true[c][~acc[c]]) for c in cl if acc[c].any() and
                  (~acc[c]).any()])
    if len(d) >= MIN_GROUP:
        b = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(N_BOOT)]
        out["paired"] = {"n_ecgs": len(d), "mean_difference": float(d.mean()), "ci95": _ci(b)}
    else:
        out["paired"] = {"n_ecgs": len(d), "mean_difference": None, "ci95": None}
    out["passes"] = bool(out["ci95"] is not None and out["ci95"][0] > 0)
    return out


def lead_tracking(pred12: np.ndarray, true12: np.ndarray) -> dict:
    """Per lead: Spearman over all printed leads, and the mean within-picture Spearman (does it know WHICH leads?)."""
    m = np.isfinite(true12)
    within = [spearman(p[k], t[k]) for p, t, k in zip(pred12, true12, m) if k.sum() >= 6]
    within = [w for w in within if np.isfinite(w)]
    return {"n_leads": int(m.sum()), "spearman_all_leads": spearman(pred12[m], true12[m]),
            "mean_within_picture": float(np.mean(within)) if within else None, "n_pictures": len(within)}


def analyse(rows: list[dict], threshold: float) -> dict:
    """Everything the rules ask, per source and per capture kind, and the two verdicts."""
    out = {"threshold": threshold, "sources": {}}
    for s in SOURCES:
        r = [x for x in rows if x["source"] == s]
        if not r:
            continue
        col = lambda q, k: [x[k] for x in q]  # noqa: E731
        res = {"tracking": tracking(col(r, "pred"), col(r, "true"), col(r, "record")),
               "acceptance": acceptance(col(r, "pred"), col(r, "true"), col(r, "record"), threshold),
               "leads": lead_tracking(np.array(col(r, "pred12"), float), np.array(col(r, "true12"), float)),
               "layout_accuracy": float(np.mean([x["layout_ok"] for x in r])), "captures": {}}
        for c in sorted({x["capture"] for x in r}):
            q = [x for x in r if x["capture"] == c]
            res["captures"][c] = {
                "tracking": tracking(col(q, "pred"), col(q, "true"), col(q, "record")),
                "acceptance": acceptance(col(q, "pred"), col(q, "true"), col(q, "record"), threshold),
                "layout_accuracy": float(np.mean([x["layout_ok"] for x in q])),
                "median_true_db": float(np.median(col(q, "true"))), "median_pred_db": float(np.median(col(q, "pred")))}
        out["sources"][s] = res
    have = [out["sources"].get(s) for s in SOURCES]
    out["score_ships"] = bool(all(h and h["tracking"]["passes"] and h["acceptance"]["passes"] for h in have))
    out["layout_ships"] = bool(all(h and h["layout_accuracy"] >= 0.9 for h in have))
    out["useful"] = {s: bool(h and h["tracking"]["spearman"] >= USEFUL_RHO) for s, h in zip(SOURCES, have)}
    caps = [c for h in have if h for c in h["captures"].values()]
    out["every_capture_kind_passes"] = bool(caps and all(c["tracking"]["passes"] and c["acceptance"]["passes"]
                                                         for c in caps))
    return out
