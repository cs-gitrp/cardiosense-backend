"""Metrics used everywhere in CardioSense, with bootstrap confidence intervals.

Every number shown on the site comes from these functions via results.write().
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10, adaptive: bool = False) -> float:
    """Expected calibration error for a binary label.

    Equal-width bins by default (matches the original notebooks); adaptive=True
    uses equal-count bins, which is less sensitive to empty bins.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
    else:
        edges = np.linspace(0, 1, n_bins + 1)
        edges[-1] = np.inf  # notebooks used [lo, hi); keep p == 1 in the last bin
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def binary_report(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(1 - y, 1 - pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
    }


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Macro AUC over labels that have both classes present (PTB-XL benchmark convention)."""
    y, p = np.asarray(y), np.asarray(p)
    cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in cols]))


def per_label_auc(y: np.ndarray, p: np.ndarray, names: list[str]) -> dict[str, float | None]:
    out = {}
    for j, n in enumerate(names):
        out[n] = float(roc_auc_score(y[:, j], p[:, j])) if 0 < y[:, j].sum() < len(y) else None
    return out


def bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray], float],
    y: np.ndarray,
    p: np.ndarray,
    n: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap over records. Resamples that make the metric undefined are skipped."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.RandomState(seed)
    stats = []
    for _ in range(n):
        idx = rng.randint(0, len(y), len(y))
        try:
            stats.append(fn(y[idx], p[idx]))
        except ValueError:
            continue
    stats = np.asarray(stats)
    return {
        "low": float(np.percentile(stats, 100 * alpha / 2)),
        "high": float(np.percentile(stats, 100 * (1 - alpha / 2))),
        "n_resamples": int(len(stats)),
    }
