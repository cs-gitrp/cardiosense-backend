"""Train DelinNet on PTB-XL folds 1-8 against 12SL; choose the epoch on fold 9. Fold 10 is never loaded here.

Loss, per beat (positions in samples of our median beat):
  - each boundary: cross-entropy of the softmax over time against a narrow Gaussian at the 12SL fiducial (sigma 2
    samples = 4 ms), plus the L1 distance of its expected position (soft-argmax) to the fiducial;
  - the three intervals (PR, QRS, QT) from the expected positions against 12SL's intervals: these do not depend on how
    well the two median beats were aligned, and are exactly what is scored;
  - auxiliary: P / QRS / T segmentation masks (BCE) and "P waves present" (BCE, from 12SL's P_Found and PR).
Selection on fold 9 uses 12SL's *intervals* (alignment-free), with a score fixed before training:
  sum over PR, QRS, QT of (median |error| / tolerance + share outside tolerance), tolerances 20, 10, 20 ms.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import plots, results
from . import BOUNDARIES
from .beat import LENGTH, normalise
from .model import build, decode, n_params

CORR_MIN = 0.80  # alignment quality required for a training label (fixed before looking at the data)
TOL = {"pr_ms": 20, "qrs_ms": 10, "qt_ms": 20}
REF = {"pr_ms": "PR_Int_Global", "qrs_ms": "QRS_Dur_Global", "qt_ms": "QT_Int_Global"}
CONFIG = {"width": 16, "kernel": 7, "epochs": 30, "batch": 64, "lr": 2e-3, "weight_decay": 1e-4, "sigma": 2.0,
          "w_l1": 0.05, "w_int": 0.05, "w_seg": 0.5, "w_p": 0.2, "shift": 12, "seed": 0}


def intervals_ms(pos: dict, p_present: float) -> dict:
    """Intervals (ms) from boundary positions (samples at 500 Hz)."""
    pr = 2.0 * (pos["qrs_on"] - pos["p_on"])
    return {"pr_ms": pr if p_present >= 0.5 and 60 <= pr <= 400 else np.nan,  # same rule as the product
            "qrs_ms": 2.0 * (pos["qrs_off"] - pos["qrs_on"]), "qt_ms": 2.0 * (pos["t_off"] - pos["qrs_on"])}


def interval_errors(pred: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Same protocol as measure_eval.py: error = ours - reference over records where both exist."""
    out = {}
    for k, col in REF.items():
        e = (pred[k] - ref[col]).dropna()
        n_ref = int(ref[col].notna().sum())
        out[k] = {"n": int(len(e)), "median_abs_error": float(e.abs().median()), "mean_error": float(e.mean()),
                  "sd": float(e.std()), "within_tolerance": float((e.abs() <= TOL[k]).mean()), "tolerance": TOL[k],
                  # stricter: a reference value we did not measure counts as outside tolerance
                  "n_reference": n_ref, "within_tolerance_all": float((e.abs() <= TOL[k]).sum() / max(n_ref, 1))}
    return out


def score(err: dict) -> float:
    """Lower is better. Missing measurements count as misses, so refusing to measure is never rewarded."""
    tot = 0.0
    for k in TOL:
        mae = err[k]["median_abs_error"]
        tot += (mae / TOL[k] if np.isfinite(mae) else 10.0) + (1 - err[k]["within_tolerance_all"])
    return float(tot)


def load(data_dir: str | Path):
    d = np.load(Path(data_dir) / "delin_data.npz")
    sl = pd.read_csv(Path(data_dir) / "12sl_global.csv").set_index("ecg_id")
    return {k: d[k] for k in d.files}, sl


def targets(labels: np.ndarray) -> np.ndarray:
    """[n, 6] 12SL fiducials in our frame -> [n, 4] boundaries (P on, QRS on, QRS off, T off)."""
    return labels[:, [0, 2, 3, 5]]


def masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segmentation targets [n, 3, L] and validity [n, 3] (a wave's mask is only scored when both its ends exist)."""
    t = np.arange(LENGTH)
    m = np.zeros((len(labels), 3, LENGTH), np.float32)
    valid = np.zeros((len(labels), 3), bool)
    for j, (a, b) in enumerate(((0, 1), (2, 3), (4, 5))):
        ok = np.isfinite(labels[:, a]) & np.isfinite(labels[:, b])
        valid[:, j] = ok
        lo, hi = np.nan_to_num(labels[:, a])[:, None], np.nan_to_num(labels[:, b])[:, None]
        m[:, j] = ((t[None] >= lo) & (t[None] <= hi) & ok[:, None]).astype(np.float32)
    return m, valid


def p_found(sl: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    r = sl.reindex(ids)
    return ((r["P_Found_Global"].fillna(1) != 0) & (r["PR_Int_Global"].fillna(0) > 0)).to_numpy(np.float32)


def predict(model, X: np.ndarray, batch: int = 256) -> list[dict]:
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            o, p = model(torch.from_numpy(X[i: i + batch]))
            outs += [decode(a, float(b)) for a, b in zip(o.numpy(), p.numpy()[:, 0])]
    return outs


def _augment(x, y, seg, rng, shift):
    """x [B,12,L] torch, y [B,4] samples (NaN = absent), seg [B,3,L]. Same random shift for input and targets."""
    import torch

    B = x.shape[0]
    s = rng.integers(-shift, shift + 1, B)
    xs, ss = torch.empty_like(x), torch.empty_like(seg)
    for i in range(B):
        k = int(s[i])
        xs[i] = torch.roll(x[i], k, dims=1)
        ss[i] = torch.roll(seg[i], k, dims=1)
        if k > 0:
            xs[i, :, :k] = x[i, :, :1]
            ss[i, :, :k] = 0
        elif k < 0:
            xs[i, :, k:] = x[i, :, -1:]
            ss[i, :, k:] = 0
    y = y + torch.from_numpy(s.astype(np.float32))[:, None]
    y[(y < 0) | (y > LENGTH - 1)] = float("nan")
    g = torch.from_numpy(rng.uniform(0.9, 1.1, (B, 12, 1)).astype(np.float32))
    noise = torch.from_numpy((rng.uniform(0, 0.02, (B, 1, 1)) * rng.standard_normal((B, 12, LENGTH))).astype(np.float32))
    ph = rng.uniform(0, 2 * np.pi, (B, 12, 1))
    wander = torch.from_numpy((rng.uniform(0, 0.05, (B, 12, 1)) * np.sin(2 * np.pi * rng.uniform(0.2, 0.8, (B, 12, 1))
                                                                       * np.arange(LENGTH) / 500 + ph)).astype(np.float32))
    drop = torch.from_numpy((rng.random((B, 12, 1)) > 0.03).astype(np.float32))
    return (xs * g + noise + wander) * drop, y, ss


def loss_fn(out, p_logit, y, seg, seg_valid, p_tgt, cfg):
    import torch
    import torch.nn.functional as F

    L = out.shape[2]
    t = torch.arange(L, dtype=torch.float32)
    logp = F.log_softmax(out[:, :4], dim=2)
    have = torch.isfinite(y)
    y0 = torch.nan_to_num(y)
    q = torch.exp(-0.5 * ((t[None, None] - y0[:, :, None]) / cfg["sigma"]) ** 2)
    q = q / q.sum(2, keepdim=True)
    ce = -(q * logp).sum(2)
    mu = (logp.exp() * t[None, None]).sum(2)
    l1 = (mu - y0).abs()
    m = have.float()
    n = m.sum().clamp(min=1)
    loss = (ce * m).sum() / n + cfg["w_l1"] * (l1 * m).sum() / n
    for a, b in ((1, 0), (2, 1), (3, 1)):  # PR = on - p_on, QRS = off - on, QT = t_off - on
        mm = (have[:, a] & have[:, b]).float()
        e = ((mu[:, a] - mu[:, b]) - (y0[:, a] - y0[:, b])).abs()
        loss = loss + cfg["w_int"] * (e * mm).sum() / mm.sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(out[:, 4:], seg, reduction="none").mean(2)
    sv = seg_valid.float()
    loss = loss + cfg["w_seg"] * (bce * sv).sum() / sv.sum().clamp(min=1)
    loss = loss + cfg["w_p"] * F.binary_cross_entropy_with_logits(p_logit[:, 0], p_tgt)
    return loss


def run(data_dir: str | Path, out: str | Path, cfg: dict | None = None, threads: int = 4, limit: int | None = None) -> dict:
    import torch

    cfg = {**CONFIG, **(cfg or {})}
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(threads)
    rng = np.random.default_rng(cfg["seed"])
    out = Path(out)
    d, sl = load(data_dir)
    fold, ok = d["fold"], d["ok"]
    lab = d["labels"]
    y_all = targets(lab)
    tr = (fold <= 8) & ok & (d["corr"] >= CORR_MIN) & np.isfinite(y_all[:, 1]) & np.isfinite(y_all[:, 2])
    va = (fold == 9) & ok
    assert not np.any(fold[tr | va] == 10)
    tri, vai = np.where(tr)[0], np.where(va)[0]
    if limit:
        tri, vai = tri[:limit], vai[: max(limit // 4, 50)]
    X = lambda idx: np.stack([normalise(d["beat"][i].astype(np.float32)) for i in idx])
    Xtr, Xva = X(tri), X(vai)
    ytr = y_all[tri].astype(np.float32)
    segtr, svtr = masks(lab[tri])
    ptr = p_found(sl, d["ecg_id"][tri])
    ref_va = sl.reindex(d["ecg_id"][vai])
    print(f"train {len(tri)} (fold 1-8, alignment corr >= {CORR_MIN}), validation {len(vai)} (fold 9)", flush=True)

    model = build(cfg["width"], cfg["kernel"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * int(np.ceil(len(tri) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    history, best, best_state = [], None, None
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(tri))
        tot = 0.0
        for i in range(0, len(perm), cfg["batch"]):
            b = perm[i: i + cfg["batch"]]
            x, y, seg = _augment(torch.from_numpy(Xtr[b]), torch.from_numpy(ytr[b]), torch.from_numpy(segtr[b]), rng, cfg["shift"])
            o, p = model(x)
            loss = loss_fn(o, p, y, seg, torch.from_numpy(svtr[b]), torch.from_numpy(ptr[b]), cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        dec = predict(model, Xva)
        pred = pd.DataFrame([intervals_ms(o["pos"], o["p_present"]) for o in dec], index=ref_va.index)
        err = interval_errors(pred, ref_va)
        sc = score(err)
        history.append({"epoch": ep, "train_loss": tot / len(tri), "val_score": sc, "seconds": time.time() - t0,
                        **{f"val_{k}_mae": err[k]["median_abs_error"] for k in TOL},
                        **{f"val_{k}_within": err[k]["within_tolerance"] for k in TOL}})
        print(json.dumps(history[-1]), flush=True)
        if best is None or sc < best["val_score"]:
            best, best_state = history[-1], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    mdir = out / "model"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": cfg}, mdir / "delinnet.pt")
    dec = predict(model, Xva)
    pred = pd.DataFrame([intervals_ms(o["pos"], o["p_present"]) for o in dec], index=ref_va.index)
    val_err = interval_errors(pred, ref_va)
    rows = [{"ecg_id": int(i), **{f"{k}": o["pos"][k] for k in BOUNDARIES}, **{f"{k}_spread": o["spread"][k] for k in BOUNDARIES},
             "p_present": o["p_present"]} for i, o in zip(d["ecg_id"][vai], dec)]
    pd.DataFrame(rows).to_csv(out / "fold9_boundaries.csv", index=False)
    _curves(history, out / "figures")
    payload = {"reference": "GE 12SL global fiducials and intervals (PTB-XL+ 1.0.1); training target is 12SL itself",
               "train": f"{len(tri)} records, PTB-XL folds 1-8 (alignment corr >= {CORR_MIN})",
               "validation": f"{len(vai)} records, fold 9 (epoch choice)", "fold_10": "beats loaded, never used (no labels, no choices)",
               "config": cfg, "parameters": n_params(model), "best_epoch": best["epoch"],
               "fold9_errors": val_err, "history": history}
    results.write(out, "delin_train", payload)
    return payload


def _curves(history, out: Path):
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    ax[0].plot(ep, [h["train_loss"] for h in history])
    ax[0].set(xlabel="epoch", ylabel="loss", title="Training loss (folds 1-8)")
    for k, c in zip(TOL, ("C0", "C1", "C2")):
        ax[1].plot(ep, [h[f"val_{k}_mae"] for h in history], color=c, label=k.replace("_ms", ""))
        ax[2].plot(ep, [h[f"val_{k}_within"] for h in history], color=c, label=k.replace("_ms", ""))
    ax[1].set(xlabel="epoch", ylabel="median |error| vs 12SL (ms)", title="Fold 9")
    ax[2].set(xlabel="epoch", ylabel="share within tolerance", title="Fold 9")
    ax[1].legend()
    fig.tight_layout()
    plots._save(fig, out, "delin_training")
