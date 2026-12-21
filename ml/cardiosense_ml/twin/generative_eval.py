"""The three checks a generated twin must pass, as defined in kaggle/job_twin_diffusion.py (numpy and torch; on Kaggle).

  classifier      what stands in for the product's classifier on a median beat
  realism         a discriminator trained to tell generated twins from real normal beats
  confinement     the product's measurement code on the beat before and after
"""
from __future__ import annotations

import numpy as np

from ..criteria import beat_morphology
from ..measure import LEADS
from . import compare as C
from .beat import AMPS
from .generative import FS, N, ON, abnormal_regions, twelve, SEGMENTS_OF


# ------------------------------------------------------------------------------------------------ small 1D networks
def build_net(n_out: int, width: int = 64, p: float = 0.3):
    """[B, 8, 140] mV -> logits: a 1D ResNet with four stages."""
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, a, b, stride):
            super().__init__()
            self.f = nn.Sequential(nn.Conv1d(a, b, 7, stride, 3, bias=False), nn.BatchNorm1d(b), nn.ReLU(),
                                   nn.Conv1d(b, b, 5, 1, 2, bias=False), nn.BatchNorm1d(b))
            self.s = nn.Sequential(nn.Conv1d(a, b, 1, stride, bias=False), nn.BatchNorm1d(b)) if a != b or stride > 1 \
                else nn.Identity()
            self.r = nn.ReLU()

        def forward(self, x):
            return self.r(self.f(x) + self.s(x))

    w = [width, width, 2 * width, 2 * width, 4 * width]
    return nn.Sequential(nn.Conv1d(8, w[0], 7, padding=3, bias=False), nn.BatchNorm1d(w[0]), nn.ReLU(),
                         *[Block(w[i], w[i + 1], 1 if i == 0 else 2) for i in range(4)],
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(p), nn.Linear(w[-1], n_out))


def train_net(x, y, xv, yv, device, seed: int = 0, epochs: int = 40, patience: int = 8, lr: float = 1e-3,
              batch: int = 256):
    """Binary cross-entropy, AdamW, one-cycle; the epoch with the best mean AUC on (xv, yv) is kept."""
    import torch
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(seed)
    net = build_net(y.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, dtype=torch.float32, device=device)
    steps = epochs * (len(x) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, kept, since = -1.0, None, 0
    for _ in range(epochs):
        net.train()
        for k in torch.randperm(len(x), device=device).split(batch):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(x[k]), y[k]).backward()
            opt.step()
            sched.step()
        p = predict(net, xv, device)
        a = float(np.mean([roc_auc_score(yv[:, j], p[:, j]) for j in range(yv.shape[1]) if 0 < yv[:, j].sum() < len(yv)]))
        if a > best:
            best, kept, since = a, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            since += 1
            if since >= patience:
                break
    net.load_state_dict(kept)
    return net.eval(), best


def predict(net, x, device, batch: int = 1024) -> np.ndarray:
    import torch

    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(b.to(device))).cpu().numpy() for b in torch.as_tensor(x).split(batch)])


# ------------------------------------------------------------------------------------------------ 2. realism
def matched_pairs(cov_gen: np.ndarray, sex_gen: np.ndarray, cov_real: np.ndarray, sex_real: np.ndarray,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One real normal beat per generated one (each used once), same sex, nearest in standardised age, rate and axis;
    generated beats in random order until the real ones run out. Returns (rows of gen, rows of real)."""
    mu, sd = cov_real.mean(axis=0), cov_real.std(axis=0) + 1e-9
    g, r = (cov_gen - mu) / sd, (cov_real - mu) / sd
    free = np.ones(len(r), bool)
    a, b = [], []
    for i in np.random.default_rng(seed).permutation(len(g)):
        k = np.flatnonzero(free & (sex_real == sex_gen[i]))
        if not len(k):
            continue
        j = k[np.argmin(((r[k] - g[i]) ** 2).sum(axis=1))]
        free[j] = False
        a.append(i)
        b.append(j)
    return np.array(a, int), np.array(b, int)


def hand_features(x: np.ndarray, basis=None):
    """PCA-64 scores, per-lead energy in four bands and per-lead peaks: for the boosted-trees discriminator."""
    f = x.reshape(len(x), -1)
    if basis is None:
        mu = f.mean(axis=0)
        basis = (mu, np.linalg.svd(f - mu, full_matrices=False)[2][:64])
    spec = np.abs(np.fft.rfft(x, axis=2)) ** 2
    hz = np.fft.rfftfreq(x.shape[2], 1 / FS)
    bands = [np.log(spec[:, :, (hz >= lo) & (hz < hi)].sum(axis=2) + 1e-9) for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 63))]
    return np.concatenate([(f - basis[0]) @ basis[1].T, *bands, x.max(axis=2), x.min(axis=2)], axis=1), basis


def realism(train: tuple, test: tuple, device, seeds=(0, 1, 2)) -> dict:
    """train, test: (generated, real), each [n, 8, 140] mV. Two discriminators; the larger test AUC is the answer."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    x = np.concatenate(train).astype(np.float32)
    y = np.r_[np.ones(len(train[0])), np.zeros(len(train[1]))]
    xt, yt = np.concatenate(test).astype(np.float32), np.r_[np.ones(len(test[0])), np.zeros(len(test[1]))]
    order = np.random.default_rng(0).permutation(len(x))
    cut = int(0.85 * len(x))
    tr, va = order[:cut], order[cut:]
    sd = x[tr].std(axis=(0, 2), keepdims=True)
    ps = []
    for s in seeds:
        net, _ = train_net(x[tr] / sd, y[tr, None], x[va] / sd, y[va, None], device, seed=s)
        ps.append(predict(net, xt / sd, device)[:, 0])
    p_net = np.mean(ps, axis=0)
    f, basis = hand_features(x)
    trees = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0).fit(f, y)
    p_tree = trees.predict_proba(hand_features(xt, basis)[0])[:, 1]
    rng, boots = np.random.default_rng(0), []
    best = p_net if roc_auc_score(yt, p_net) >= roc_auc_score(yt, p_tree) else p_tree
    for _ in range(500):
        i = rng.integers(0, len(yt), len(yt))
        boots.append(roc_auc_score(yt[i], best[i]))
    a, b = float(roc_auc_score(yt, p_net)), float(roc_auc_score(yt, p_tree))
    return {"network": round(a, 4), "trees": round(b, 4), "auc": round(max(a, b), 4),
            "ci95": [round(float(np.percentile(boots, q)), 4) for q in (2.5, 97.5)],
            "n_train": int(len(x)), "n_test": int(len(xt))}


# ------------------------------------------------------------------------------------------------ 3. confinement
def measure_beat(x: np.ndarray, rate: float, runner) -> dict | None:
    """The product's measurements on one model beat [8, 140] mV: the learned delineation on it, then the same wave
    heights as a reading (beat.describe's shape, without the wave). None if no QRS is found.

    The delineation model wants 640 samples at 500 Hz with R at 250: the beat is interpolated and its ends are held."""
    from scipy.signal import resample_poly

    from ..criteria import BASELINE_MS
    from ..criteria import FS as FS5
    from ..delineation.beat import LENGTH, PRE
    from ..delineation.measure_learned import delineate, learned_intervals

    w = twelve(x).T  # [140, 12]
    pad = 20
    up = resample_poly(np.pad(w, ((pad, pad), (0, 0)), mode="edge"), 4, 1, axis=0)[pad * 4:-pad * 4]
    on0 = ON * 4
    two = up[:, LEADS.index("II")]
    r = on0 + int(np.argmax(np.abs(two[on0:on0 + 70] - two[on0])))
    full = np.pad(up, ((PRE, LENGTH), (0, 0)), mode="edge")[r:r + LENGTH]  # R at PRE
    d = delineate(full.astype(np.float32), runner)
    vals, _ = learned_intervals(d)
    on, off = int(round(d["pos"]["qrs_on"])), int(round(d["pos"]["qrs_off"]))
    if off - on < 20 or on < 60 or off > LENGTH - 60:
        return None
    lo, hi = on + int(BASELINE_MS[0] * FS5 / 1000), on + int(BASELINE_MS[1] * FS5 / 1000)
    beat = full - full[lo:hi + 1].mean(axis=0, keepdims=True)
    m = beat_morphology({"beat": beat, "on": on, "off": off, "rr_s": 60.0 / rate, "r0": PRE, "source": "learned",
                         "n_beats": 1}, {l: None for l in LEADS})["leads"]
    key = {"r_mv": "r_max_mv", "s_mv": "s_mv", "q_mv": "q_mv", "st60_mv": "st60_mv", "t_mv": "t_mv"}
    amps = {k: [None if m[l][v] is None else float(m[l][v]) for l in LEADS] for k, v in key.items()}
    pr = float(vals["pr_ms"]) if np.isfinite(vals["pr_ms"]) else None
    amps["p_mv"] = [None] * 12
    if pr is not None:
        seg = beat[max(0, on - int(pr / 2)):on - 10]
        if len(seg):
            amps["p_mv"] = [float(seg[np.argmax(np.abs(seg[:, j])), j]) for j in range(12)]
    qt = float(vals["qt_ms"])
    assert set(amps) == set(AMPS)
    return {"amps": amps, "intervals": {"heart_rate_bpm": rate, "pr_ms": pr, "qrs_ms": float(vals["qrs_ms"]), "qt_ms": qt,
                                        "qtc_ms": qt / np.cbrt(60.0 / rate), "axis_deg": None}}


def confined(before: dict, after: dict, codes: set, cal: dict) -> dict:
    """Are the notable differences (compare.py, the product's calibration) all in the segments the labels are about?"""
    allowed = {s for r in abnormal_regions(codes) for s in SEGMENTS_OF[r]}
    c = C.compare(before, after, cal, p_ok=before["intervals"]["pr_ms"] is not None)
    notable = [s["id"] for s in c["segments"] if s["notable"]]
    return {"confined": set(notable) <= allowed, "notable": notable, "outside": sorted(set(notable) - allowed)}


def memorised(gen: np.ndarray, train: np.ndarray, held_out: np.ndarray) -> dict:
    """Nearest training beat (RMS over leads and time, mV) of generated beats and of held-out real normal ones: a
    generator that copies its training beats would sit much nearer to them than real new people do."""
    def near(a):
        t = train.reshape(len(train), -1)
        tt = (t ** 2).sum(axis=1)
        out = []
        for s in range(0, len(a), 256):
            q = a[s:s + 256].reshape(-1, t.shape[1])
            d = (q ** 2).sum(axis=1)[:, None] + tt[None] - 2 * q @ t.T
            out.append(np.sqrt(np.maximum(d.min(axis=1), 0) / (8 * N)))
        return np.concatenate(out)

    g, h = near(gen), near(held_out)
    q = lambda v: {str(p): round(float(np.percentile(v, p)), 4) for p in (1, 10, 50)}
    return {"generated_to_training_mV": q(g), "held_out_real_to_training_mV": q(h),
            "generated_nearer_than_1_percent_of_real": round(float((g < np.percentile(h, 1)).mean()), 4)}
