"""Publication figures, saved with every run (PNG at 200 dpi + PDF for papers).

Figures go to results/figures/<run>/ next to the results JSON, so each image can
be traced to the numbers and code that made it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "savefig.bbox": "tight",
})


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    return out / f"{name}.png"


def training_curves(history: list[dict], out: Path, title: str = "") -> Path:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    if "val_loss" in history[0]:
        ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set(xlabel="epoch", ylabel="BCE loss", title="Loss")
    ax[0].legend()
    key = "val_selection" if "val_selection" in history[0] else "val_macro_auc"  # masked runs select on a blend
    ax[1].plot(ep, [h[key] for h in history], color="C2")
    best = int(np.argmax([h[key] for h in history]))
    ax[1].scatter([ep[best]], [history[best][key]], color="C3", zorder=3, label=f"best {history[best][key]:.4f}")
    ax[1].set(xlabel="epoch", ylabel="macro AUC", title="Validation macro AUC")
    ax[1].legend()
    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    return _save(fig, out, "training_curves")


def roc_grid(y: np.ndarray, p: np.ndarray, names: list[str], out: Path, max_labels: int = 12) -> Path:
    prev = y.mean(0)
    order = np.argsort(-prev)[:max_labels]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for j in order:
        if 0 < y[:, j].sum() < len(y):
            fpr, tpr, _ = roc_curve(y[:, j], p[:, j])
            ax.plot(fpr, tpr, lw=1, label=names[j])
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (most common labels)")
    ax.legend(fontsize=6, ncol=2)
    return _save(fig, out, "roc_curves")


def reliability(y: np.ndarray, p: np.ndarray, out: Path, name: str = "reliability", bins: int = 10,
                label: str = "") -> Path:
    """Reliability diagram pooled over all labels (multi-label) or for one binary label."""
    y, p = np.ravel(y), np.ravel(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    conf = np.array([p[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
    acc = np.array([y[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
    count = np.array([(idx == b).sum() for b in range(bins)])
    fig, ax = plt.subplots(2, 1, figsize=(4, 5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].plot(conf, acc, "o-", ms=4)
    ax[0].set(ylabel="Observed frequency", title=f"Reliability {label}".strip())
    ax[1].bar(edges[:-1], count, width=1 / bins, align="edge", alpha=0.6)
    ax[1].set(xlabel="Predicted probability", ylabel="count", yscale="log")
    return _save(fig, out, name)


def forest(rows: list[tuple[str, float, float, float]], out: Path, name: str, xlabel: str = "AUC") -> Path:
    """rows: (label, point, low, high)."""
    fig, ax = plt.subplots(figsize=(5, 0.28 * len(rows) + 1))
    for i, (lab, pt, lo, hi) in enumerate(rows):
        ax.errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", ms=3, capsize=2, color="C0")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel=xlabel)
    return _save(fig, out, name)
