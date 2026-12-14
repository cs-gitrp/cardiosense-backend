"""Train one model on one PTB-XL task from the prepared cache (run on a Kaggle GPU).

Protocol (PTB-XL benchmark): train on folds 1-8, choose the epoch on fold 9 (validation macro AUC),
predict fold 9 and fold 10 once with the chosen weights. Fold 10 is never used for any choice.

Scratch models (100 Hz): random 2.5 s windows for training; at prediction, logits are averaged over
sliding 2.5 s windows (stride 1.25 s) covering the whole record.
ECGFounder (500 Hz): the full 10 s record, its own preprocessing (done in prepare.py).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TrainConfig:
    task: str = "superdiagnostic"
    arch: str = "xresnet1d101"
    seed: int = 0
    epochs: int = 50
    batch_size: int = 128
    lr: float = 3e-3   # 1e-2 diverged on the 71-label task under fp16 (12 Dec); 3e-3 + gradient clipping
    weight_decay: float = 1e-2
    clip_grad: float = 1.0
    patience: int = 10   # stop after this many epochs without a better validation macro AUC (saves GPU quota)
    window: int = 250          # samples (100 Hz scratch models); ignored for ecgfounder
    stride: int = 125
    checkpoint: str | None = None   # ECGFounder pretrained weights
    backbone_lr_mult: float = 0.1   # fine-tuning: backbone lr = lr * mult
    num_workers: int = 2
    masked: bool = False   # lead-presence-aware (24 input channels; trained on missing-lead / printout patterns)
    wander: float = 0.0    # share of training records given simulated baseline wander (augment_wander)
    tag: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def run_name(self) -> str:
        return f"{self.task}_{self.arch}{'_masked' if self.masked else ''}_s{self.seed}{('_' + self.tag) if self.tag else ''}"


def augment_wander(n: int, fs: float, rng: np.random.Generator, max_mv: float = 2.5) -> np.ndarray:
    """Simulated baseline wander [n, 12] in mV: 1-3 slow components (0.05-0.6 Hz) with a different strength in each
    lead (electrodes and breathing move leads unequally) plus a linear drift. Broader than the single 0.15-0.4 Hz
    sinusoid the gate-vs-harm evaluation uses, so that test stays a held-out form of wander."""
    t = np.arange(n) / fs
    w = np.zeros((n, 12), np.float32)
    amp = rng.uniform(0.0, max_mv)
    for _ in range(rng.integers(1, 4)):
        f, ph = rng.uniform(0.05, 0.6), rng.uniform(0, 2 * np.pi)
        w += (np.sin(2 * np.pi * f * t + ph)[:, None] * rng.uniform(0.2, 1.0, 12)[None]).astype(np.float32)
    w = w / max(np.abs(w).max(), 1e-6) * amp
    drift = rng.uniform(-0.5, 0.5, 12) * amp * (t / t[-1] - 0.5)[:, None]
    return (w + drift).astype(np.float32)


def load_task(cache: Path, task: str, rate: int):
    meta = pd.read_csv(cache / "meta.csv")
    manifest = json.loads((cache / "manifest.json").read_text())
    classes = manifest["classes"][task]
    labs = meta[f"labels_{task}"].map(json.loads)
    keep = labs.map(len) > 0
    y = np.zeros((len(meta), len(classes)), np.float32)
    col = {c: j for j, c in enumerate(classes)}
    for i, ls in enumerate(labs):
        for c in ls:
            y[i, col[c]] = 1
    # fits in Kaggle RAM (0.5 GB / 2.6 GB as float16); random access from the input disk is much slower
    x = np.load(cache / ("X100.npy" if rate == 100 else "X500f.npy"))
    folds = meta["strat_fold"].to_numpy()
    idx = {
        "train": np.where(keep & (folds <= 8))[0],
        "val": np.where(keep & (folds == 9))[0],
        "test": np.where(keep & (folds == 10))[0],
    }
    return x, y, meta, classes, idx


def _channel_stats(x: np.ndarray, rows: np.ndarray, n: int = 3000, seed: int = 0):
    rng = np.random.default_rng(seed)
    sub = np.asarray(x[np.sort(rng.choice(rows, min(n, len(rows)), replace=False))], dtype=np.float32)
    return sub.mean(axis=(0, 1)), sub.std(axis=(0, 1)) + 1e-6


def _seed_worker(worker_id: int) -> None:
    """DataLoader workers start with copies of NumPy's global state, so random crops/masks would repeat across
    workers. torch gives each worker (and each epoch) a distinct seed; pass it on to NumPy."""
    import torch

    np.random.seed((torch.initial_seed() + worker_id) % 2**32)


def train(cfg: TrainConfig, cache: str | Path, out: str | Path) -> dict:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    from . import masks, metrics, plots
    from .nn.models import build

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    cache, out = Path(cache), Path(out)
    run_dir = out / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    founder = cfg.arch == "ecgfounder"
    rate = 500 if founder else 100
    x, y, meta, classes, idx = load_task(cache, cfg.task, rate)
    if founder:
        mean, std = np.zeros(12, np.float32), np.ones(12, np.float32)  # already z-scored per record
    else:
        mean, std = _channel_stats(x, idx["train"], seed=cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class TrainSet(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            raw = np.asarray(x[r], np.float32)
            if cfg.wander and not founder and np.random.rand() < cfg.wander:
                rng_w = np.random.default_rng(np.random.randint(0, 2**31 - 1))
                raw = raw + augment_wander(raw.shape[0], 100.0, rng_w)
            sig = (raw - mean) / std
            if cfg.masked:  # new rng per item from the (worker-seeded) global state
                rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
                sig = masks.apply(sig, masks.training_mask(sig.shape[0], rng))
            if not founder:
                s = np.random.randint(0, sig.shape[0] - cfg.window + 1)
                sig = sig[s : s + cfg.window]
            return torch.from_numpy(np.ascontiguousarray(sig.T)), torch.from_numpy(y[r])

    if cfg.masked and founder:
        raise ValueError("masked training is for the 100 Hz scratch models")
    model = build(cfg.arch, len(classes), cfg.checkpoint, c_in=24 if cfg.masked else 12).to(device)
    if founder:
        head = [p for n, p in model.named_parameters() if n.startswith("dense.")]
        body = [p for n, p in model.named_parameters() if not n.startswith("dense.")]
        groups = [{"params": body, "lr": cfg.lr * cfg.backbone_lr_mult}, {"params": head, "lr": cfg.lr}]
    else:
        groups = [{"params": model.parameters(), "lr": cfg.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    loader = DataLoader(TrainSet(idx["train"]), batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.num_workers, pin_memory=device == "cuda", worker_init_fn=_seed_worker)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=cfg.epochs * len(loader), pct_start=0.3)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    @torch.no_grad()
    def predict(rows: np.ndarray, scenario: str = "full") -> np.ndarray:
        model.eval()
        outs, bs = [], (64 if founder else 256)
        for b in range(0, len(rows), bs):
            sig = (np.asarray(x[rows[b : b + bs]], np.float32) - mean) / std
            if cfg.masked:
                m = masks.scenario_mask(scenario, sig.shape[1])
                sig = np.stack([masks.apply(s_, m) for s_ in sig])
            t = torch.from_numpy(np.ascontiguousarray(sig.transpose(0, 2, 1))).to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                if founder:
                    logits = model(t).float()
                else:
                    starts = list(range(0, t.shape[-1] - cfg.window + 1, cfg.stride))
                    logits = torch.stack([model(t[..., s : s + cfg.window]).float() for s in starts]).mean(0)
            outs.append(logits.cpu().numpy())
        return np.concatenate(outs)

    history, best, best_state, best_epoch = [], -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, n = 0.0, 0
        bad_steps = 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                bad_steps += 1
                if bad_steps > 20:
                    raise RuntimeError(f"[{cfg.run_name}] training diverged in epoch {epoch}: loss is not finite")
                continue  # skip the batch; the schedule only advances with real optimiser steps
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(xb)
            n += len(xb)
        # fp16 overflow can corrupt BatchNorm running statistics while the training loss still looks fine
        broken = [k for k, v in model.state_dict().items() if v.is_floating_point() and not torch.isfinite(v).all()]
        if broken or n == 0:
            raise RuntimeError(f"[{cfg.run_name}] training diverged in epoch {epoch}: non-finite {broken[:3] or 'loss'}")
        val_logits = predict(idx["val"])
        if not np.isfinite(val_logits).all():
            raise RuntimeError(f"[{cfg.run_name}] validation predictions are not finite in epoch {epoch}")
        full_auc = metrics.macro_auc(y[idx["val"]], val_logits)
        extra = {}
        if cfg.masked:  # choose the epoch for both uses: full recordings and digitised printouts
            extra["val_macro_auc_print3x4"] = metrics.macro_auc(y[idx["val"]], predict(idx["val"], "print3x4"))
            val_auc = (full_auc + extra["val_macro_auc_print3x4"]) / 2
        else:
            val_auc = full_auc
        val_loss = float(F.binary_cross_entropy_with_logits(torch.from_numpy(val_logits), torch.from_numpy(y[idx["val"]])))
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_macro_auc": full_auc,
                        **extra, "val_selection": val_auc, "seconds": round(time.time() - t0, 1)})
        print(f"[{cfg.run_name}] epoch {epoch}/{cfg.epochs} loss {total / n:.4f} val_loss {val_loss:.4f} "
              f"val_auc {val_auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val_auc > best:
            best, best_epoch = val_auc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif cfg.patience and epoch - best_epoch >= cfg.patience:
            print(f"[{cfg.run_name}] early stop: no improvement for {cfg.patience} epochs", flush=True)
            break

    model.load_state_dict(best_state)
    val_logits, test_logits = predict(idx["val"]), predict(idx["test"])
    scenario_logits = {}
    if cfg.masked:
        for sc in masks.EVAL_SCENARIOS[1:]:
            scenario_logits[f"val_logits_{sc}"] = predict(idx["val"], sc)
            scenario_logits[f"test_logits_{sc}"] = predict(idx["test"], sc)
    np.savez_compressed(
        run_dir / "predictions.npz", classes=np.array(classes),
        val_ids=meta["ecg_id"].to_numpy()[idx["val"]], val_logits=val_logits, val_y=y[idx["val"]],
        test_ids=meta["ecg_id"].to_numpy()[idx["test"]], test_logits=test_logits, test_y=y[idx["test"]],
        **scenario_logits,
    )
    torch.save({"state_dict": best_state, "classes": classes, "mean": mean, "std": std, "config": asdict(cfg)},
               run_dir / "model.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    plots.training_curves(history, run_dir / "figures", title=cfg.run_name)
    summary = {
        "run": cfg.run_name, "config": asdict(cfg), "n_classes": len(classes),
        "n": {k: int(len(v)) for k, v in idx.items()},
        "best_epoch": best_epoch, "best_val_macro_auc": history[best_epoch - 1]["val_macro_auc"],
        "best_val_selection": best,
        "selection": ("mean of full and print3x4 validation macro AUC" if cfg.masked else "validation macro AUC"),
        "test_macro_auc_point": metrics.macro_auc(y[idx["test"]], test_logits),
        "test_macro_auc_by_scenario": {sc: metrics.macro_auc(y[idx["test"]], scenario_logits[f"test_logits_{sc}"])
                                       for sc in masks.EVAL_SCENARIOS[1:]} if cfg.masked else None,
        "epochs_run": len(history), "stopped_early": len(history) < cfg.epochs,
        "minutes": round((time.time() - t0) / 60, 1), "device": device,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{cfg.run_name}] done: val {best:.4f}  test {summary['test_macro_auc_point']:.4f}  "
          f"{summary['minutes']} min", flush=True)
    return summary
