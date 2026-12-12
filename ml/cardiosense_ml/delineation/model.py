"""DelinNet: a small 1D U-Net over the 12-lead median beat, and the decoding of its output into boundary times.

Why this shape: a boundary is a local event (where the QRS starts) whose meaning depends on the whole beat (is this
bump the end of T or a U wave? is this notch still QRS?). A U-Net gives sample-level resolution from the skip
connections and whole-beat context from the bottleneck (receptive field > 1 s).

Outputs, per median beat [12, 640]:
  - 4 boundary channels (P on, QRS on, QRS off, T off): one logit per sample, a softmax over time gives where the
    boundary is; the spread of that distribution is the model's own uncertainty (used by the hybrid rule);
  - 3 segmentation channels (P, QRS, T wave present at this sample): an auxiliary task that helps training and
    gives the picture for the report;
  - 1 logit: are there P waves at all (no P onset is reported in atrial fibrillation).
"""
from __future__ import annotations

import numpy as np

from . import BOUNDARIES

N_BOUND, N_SEG = len(BOUNDARIES), 3
LOCAL = 8  # samples (16 ms) each side of the most likely sample used for the sub-sample position


def build(width: int = 16, k: int = 7):
    import torch
    import torch.nn as nn

    def block(cin, cout, dil=1):
        return nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=dil * (k // 2), dilation=dil, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
            nn.Conv1d(cout, cout, k, padding=dil * (k // 2), dilation=dil, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
        )

    class DelinNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [width, width * 2, width * 3, width * 4, width * 5]
            self.enc = nn.ModuleList([block(12, ch[0])] + [block(ch[i - 1], ch[i]) for i in range(1, 4)])
            self.pool = nn.MaxPool1d(2)
            self.mid = nn.Sequential(block(ch[3], ch[4], 1), block(ch[4], ch[4], 2), block(ch[4], ch[4], 4))
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.dec = nn.ModuleList([block(ch[4] + ch[3], ch[3]), block(ch[3] + ch[2], ch[2]),
                                      block(ch[2] + ch[1], ch[1]), block(ch[1] + ch[0], ch[0])])
            self.head = nn.Conv1d(ch[0], N_BOUND + N_SEG, 1)
            self.p_head = nn.Linear(2 * ch[4], 1)

        def forward(self, x):  # x [B, 12, L], L divisible by 16
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x if i == 0 else self.pool(x))
                skips.append(x)
            x = self.mid(self.pool(x))
            p_logit = self.p_head(torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1))
            for d, s in zip(self.dec, reversed(skips)):
                x = d(torch.cat([self.up(x), s], dim=1))
            return self.head(x), p_logit  # [B, 7, L], [B, 1]

    return DelinNet()


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def decode(out: np.ndarray, p_logit: float) -> dict:
    """out: [7, L] raw model output for one beat. Positions in samples of the median beat (R at beat.PRE).

    position: probability-weighted mean within +-LOCAL samples of the most likely sample (sub-sample, and immune to a
              second, smaller mode elsewhere); spread: SD of the whole distribution (a second mode makes it large);
    mass: probability within +-LOCAL samples (how much of its belief the model puts on that spot).
    """
    L = out.shape[1]
    t = np.arange(L, dtype=np.float64)
    pos, spread, mass = {}, {}, {}
    for i, name in enumerate(BOUNDARIES):
        p = softmax(out[i].astype(np.float64))
        k = int(np.argmax(p))
        lo, hi = max(0, k - LOCAL), min(L, k + LOCAL + 1)
        w = p[lo:hi]
        pos[name] = float((w * t[lo:hi]).sum() / w.sum())
        mu = float((p * t).sum())
        spread[name] = float(np.sqrt((p * (t - mu) ** 2).sum()))
        mass[name] = float(w.sum())
    return {"pos": pos, "spread": spread, "mass": mass, "p_present": float(1 / (1 + np.exp(-p_logit))),
            "seg": 1 / (1 + np.exp(-out[N_BOUND:].astype(np.float64)))}
