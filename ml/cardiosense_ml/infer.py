"""Load a trained run and predict exactly as training evaluated it (same scaling, same window averaging)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_run(run_dir: str | Path, device: str | None = None):
    import torch

    from .nn.models import build

    ck = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build(cfg["arch"], len(ck["classes"]), c_in=24 if cfg.get("masked") else 12)
    model.load_state_dict(ck["state_dict"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), ck, device


def predict_logits(model, ck, x: np.ndarray, device: str, batch: int = 256) -> np.ndarray:
    """x: [n, time, 12] in the run's input space (mV at 100 Hz, or ECGFounder-preprocessed 500 Hz).

    Lead-presence-aware ("masked") models accept NaN (or inf) for samples or leads that were not recorded; a 2.5 s
    window with nothing recorded in it does not vote (training never showed the model an empty window), and a record
    with nothing recorded at all is refused.
    """
    import torch

    from . import masks

    cfg = ck["config"]
    mean, std = np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32)
    founder = cfg["arch"] == "ecgfounder"
    win, stride = cfg.get("window", 250), cfg.get("stride", 125)
    if not founder and x.shape[1] < win:
        raise ValueError(f"records must be at least {win} samples ({win / 100:g} s at 100 Hz); got {x.shape[1]}")
    outs = []
    with torch.no_grad():
        for b in range(0, len(x), batch):
            raw = np.asarray(x[b : b + batch], np.float32)
            if cfg.get("masked"):
                m = masks.mask_from_nan(raw)
                if not m.reshape(len(m), -1).any(axis=1).all():
                    raise ValueError("a record has no recorded samples at all")
                sig = np.concatenate([np.nan_to_num((raw - mean) / std, posinf=0.0, neginf=0.0) * m, m], axis=2)
            else:
                if not np.isfinite(raw).all():
                    raise ValueError("this model needs all 12 leads complete; use a lead-presence-aware model")
                sig = (raw - mean) / std
            t = torch.from_numpy(np.ascontiguousarray(sig.transpose(0, 2, 1))).to(device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=device == "cuda"):
                if founder:
                    z = model(t).float()
                else:
                    starts = list(range(0, t.shape[-1] - win + 1, stride))
                    zs = torch.stack([model(t[..., s : s + win]).float() for s in starts])  # [windows, n, classes]
                    if cfg.get("masked"):  # windows with nothing recorded do not vote
                        w = torch.stack([(t[:, 12:, s : s + win] > 0).flatten(1).any(1) for s in starts]).float()
                        if (w.sum(0) == 0).any():
                            raise ValueError("a record has no 2.5 s window with any recorded samples")
                        z = (zs * w[..., None]).sum(0) / w.sum(0)[:, None]
                    else:
                        z = zs.mean(0)
            outs.append(z.cpu().numpy())
    return np.concatenate(outs)
