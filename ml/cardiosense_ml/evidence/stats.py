"""Small, fast statistics for the evidence files. Every function returns its counts with its numbers."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

TOO_FEW = 10  # plan v2 feature 30: findings with fewer than 10 test positives are marked "too few examples"


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """ROC AUC by ranks (ties count half); None unless both classes are present."""
    y = np.asarray(y).astype(bool)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return None
    r = rankdata(p)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auc_columns(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """AUC per column of [n, k] arrays; NaN where a column lacks a class."""
    y = np.asarray(y).astype(bool)
    r = np.apply_along_axis(rankdata, 0, np.asarray(p, float))
    npos = y.sum(axis=0).astype(float)
    nneg = len(y) - npos
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((r * y).sum(axis=0) - npos * (npos + 1) / 2) / (npos * nneg)
    out[(npos == 0) | (nneg == 0)] = np.nan
    return out


def boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def auc_with_ci(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> dict:
    """AUC per column with percentile 95% CIs from the given bootstrap resamples (idx [n_boot, n]).
    Returns arrays: auc, low, high (NaN where undefined) and positives/negatives."""
    y = np.asarray(y)
    point = auc_columns(y, p)
    boots = np.stack([auc_columns(y[i], p[i]) for i in idx]) if len(idx) else np.empty((0, y.shape[1]))
    with np.errstate(invalid="ignore"), _quiet():
        low = np.nanpercentile(boots, 2.5, axis=0) if len(idx) else np.full(y.shape[1], np.nan)
        high = np.nanpercentile(boots, 97.5, axis=0) if len(idx) else np.full(y.shape[1], np.nan)
    low[np.isnan(point)] = np.nan
    high[np.isnan(point)] = np.nan
    return {"auc": point, "low": low, "high": high, "boots": boots,
            "positives": y.sum(axis=0).astype(int), "negatives": (len(y) - y.sum(axis=0)).astype(int)}


class _quiet:
    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def at_cutoff(y: np.ndarray, flagged: np.ndarray) -> dict:
    """Sensitivity, specificity and PPV of a yes/no flag, with the four counts. None where a rate is undefined."""
    y = np.asarray(y).astype(bool)
    f = np.asarray(flagged).astype(bool)
    tp, fp = int((y & f).sum()), int((~y & f).sum())
    fn, tn = int((y & ~f).sum()), int((~y & ~f).sum())
    rate = lambda a, b: round(a / (a + b), 4) if a + b else None
    return {"n": len(y), "positives": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": rate(tp, fn), "specificity": rate(tn, fp), "ppv": rate(tp, fp)}


def r4(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Calibration curve: equal-width probability bins, each with n, mean predicted and observed rate."""
    y = np.asarray(y, float).ravel()
    p = np.asarray(p, float).ravel()
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = k == b
        n = int(m.sum())
        out.append({"low": round(edges[b], 2), "high": round(edges[b + 1], 2), "n": n,
                    "mean_predicted": r4(p[m].mean()) if n else None, "observed": r4(y[m].mean()) if n else None})
    return out
