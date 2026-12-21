"""The generative twin: a conditional diffusion model that redraws only the abnormal part of a person's median beat.

Everything that is measured about it, and the rules it must pass to ship, are fixed in kaggle/job_twin_diffusion.py.
This module is the model and its inputs.

Beat      [8, 144]: leads I, II, V1-V6 (the other four follow from I and II exactly), 0.05-40 Hz, 125 Hz, QRS onset at
          sample 50 (400 ms), the last 4 samples are padding. mV divided by one SD per lead over folds 1-8.
Task      fill a masked region of a beat given the rest of the beat and the person (age, sex, rate, axis, PR), as a
          beat of a given class. Trained on every PTB-XL beat of folds 1-8 with its own labels; asked for the class
          "normal" at use. The region is one or more of P (start to just before the QRS), QRS and STT (end of the QRS to
          the end), so what is outside the region stays the person's own by construction.
Diffusion v-prediction, cosine schedule, 1000 steps trained, DDIM 50 steps at use, classifier-free guidance on class.
"""
from __future__ import annotations

import math

import numpy as np

from ..measure import LEADS
from .library import BOUNDS, IVS, clamp_axis, unpack

IND = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
IND_IDX = [LEADS.index(l) for l in IND]
FS = 125
N, PAD = 140, 144
ON = 50  # QRS onset
MARGIN = 2  # samples (16 ms) left to the model before a regenerated QRS, and after a regenerated P region
REGIONS = ("P", "QRS", "STT")
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
N_COND = len(CLASSES) + 1  # plus "clean normal" (build.label_rule)
COV = ("age", "sex", "rate", "axis_sin", "axis_cos", "pr")


# ------------------------------------------------------------------------------------------------ beats and covariates
def to_model(wave: np.ndarray) -> np.ndarray:
    """[n, 280, 12] mV at 250 Hz (library frame) -> [n, 8, 140] mV at 125 Hz, 0.05-40 Hz."""
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(wave, np.float64)[:, :, IND_IDX]
    x = np.pad(x, ((0, 0), (60, 60), (0, 0)), mode="edge")
    x = sosfiltfilt(butter(4, 40.0, fs=250, output="sos"), x, axis=1)[:, 60:-60]
    return x[:, ::2].transpose(0, 2, 1).astype(np.float32)


def twelve(x: np.ndarray) -> np.ndarray:
    """[..., 8, T] -> [..., 12, T]: III, aVR, aVL and aVF from I and II."""
    i, ii = x[..., 0, :], x[..., 1, :]
    return np.stack([i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2, *[x[..., k, :] for k in range(2, 8)]], axis=-2)


def covariates(b: dict, clamp: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """library arrays -> (values [n, 6] around 0 with SD about 1, known [n, 6]). clamp: the axis a normal beat gets."""
    iv = {k: b["intervals"][:, j].astype(float) for j, k in enumerate(IVS)}
    ax = iv["axis_deg"]
    if clamp:
        ax = np.array([clamp_axis(a) if np.isfinite(a) else a for a in ax])
    r = np.radians(ax)
    v = np.stack([(b["age"] - 60.0) / 17.0, b["sex"] * 2.0 - 1.0, (iv["heart_rate_bpm"] - 70.0) / 15.0, np.sin(r),
                  np.cos(r), (iv["pr_ms"] - 160.0) / 30.0], axis=1)
    known = np.isfinite(v)
    return np.nan_to_num(v).astype(np.float32), known.astype(np.float32)


def classes(codes: list[set], diagnostic_class: dict[str, str], clean: np.ndarray) -> np.ndarray:
    out = np.zeros((len(codes), N_COND), np.float32)
    for i, sc in enumerate(codes):
        for c in sc:
            k = diagnostic_class.get(c)
            if k in CLASSES:
                out[i, CLASSES.index(k)] = 1
    out[:, -1] = clean
    return out


def qrs_off_sample(b: dict) -> np.ndarray:
    """End of the QRS in model samples."""
    return ON + np.round(b["bounds"][:, BOUNDS.index("qrs_off")] * FS / 1000.0).astype(int)


def region_mask(regions, off: int, jitter: int = 0) -> np.ndarray:
    """[PAD] 1 where the model draws, 0 where the person's beat stays."""
    m = np.zeros(PAD, np.float32)
    if "P" in regions:
        m[:ON - MARGIN] = 1
    if "QRS" in regions:
        m[ON - MARGIN:max(off + jitter, ON + 4)] = 1
    if "STT" in regions:
        m[min(max(off + jitter, ON + 4), N - 10):] = 1
    return m


class Beats:
    """What training and evaluation need, for rows of beats.npz."""

    def __init__(self, b: dict, codes: list[set], diagnostic_class: dict, clean: np.ndarray, sd=None):
        self.b = b
        self.mv = to_model(unpack(b["wave"]))
        self.sd = np.asarray(sd if sd is not None else self.mv.std(axis=(0, 2)), np.float32)
        x = self.mv / self.sd[None, :, None]
        self.x = np.concatenate([x, np.repeat(x[:, :, -1:], PAD - N, axis=2)], axis=2).astype(np.float32)
        self.cov, self.known = covariates(b)
        self.y = classes(codes, diagnostic_class, clean)
        self.off = qrs_off_sample(b)

    def to_mv(self, x: np.ndarray) -> np.ndarray:
        return x[:, :, :N] * self.sd[None, :, None]


# ------------------------------------------------------------------------------------------------ the network
def build_unet(ch=(96, 160, 224, 256), emb: int = 256, dropout: float = 0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Res(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 5, padding=2)
            self.film = nn.Linear(emb, 2 * cout)
            self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 5, padding=2)
            self.drop = nn.Dropout(dropout)
            self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
            nn.init.zeros_(self.c2.weight)
            nn.init.zeros_(self.c2.bias)

        def forward(self, x, e):
            h = self.c1(F.silu(self.n1(x)))
            s, t = self.film(F.silu(e))[:, :, None].chunk(2, dim=1)
            return self.skip(x) + self.c2(self.drop(F.silu(self.n2(h) * (1 + s) + t)))

    class Attn(nn.Module):
        def __init__(self, c, length):
            super().__init__()
            self.n, self.a = nn.GroupNorm(8, c), nn.MultiheadAttention(c, 4, batch_first=True)
            self.pos = nn.Parameter(torch.zeros(1, length, c))

        def forward(self, x):
            h = self.n(x).transpose(1, 2) + self.pos
            return x + self.a(h, h, h, need_weights=False)[0].transpose(1, 2)

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.t = nn.Sequential(nn.Linear(128, emb), nn.SiLU(), nn.Linear(emb, emb))
            self.c = nn.Sequential(nn.Linear(2 * len(COV), emb), nn.SiLU(), nn.Linear(emb, emb))
            self.y = nn.Sequential(nn.Linear(N_COND + 1, emb), nn.SiLU(), nn.Linear(emb, emb))
            self.inp = nn.Conv1d(8 + 8 + 1, ch[0], 5, padding=2)
            self.down, self.pool, c = nn.ModuleList(), nn.ModuleList(), ch[0]
            for i, k in enumerate(ch):
                self.down.append(nn.ModuleList([Res(c, k), Res(k, k), Attn(k, PAD >> i) if i >= 2 else nn.Identity()]))
                self.pool.append(nn.Conv1d(k, k, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
                c = k
            self.mid = nn.ModuleList([Res(c, c), Attn(c, PAD >> (len(ch) - 1)), Res(c, c)])
            self.up, self.lift = nn.ModuleList(), nn.ModuleList()
            for i, k in reversed(list(enumerate(ch))):
                self.up.append(nn.ModuleList([Res(c + k, k), Res(k, k), Attn(k, PAD >> i) if i >= 2 else nn.Identity()]))
                self.lift.append(nn.Conv1d(k, k, 3, padding=1))
                c = k
            self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 8, 5, padding=2))
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

        def forward(self, x, t, ctx, mask, cov, known, y, use_y):
            """x [B, 8, PAD]; t in [0, 1]; ctx: the beat outside the mask; y used where use_y = 1 (else: no class)."""
            f = torch.exp(torch.linspace(0, math.log(1000.0), 64, device=x.device))
            a = t[:, None] * f[None]
            e = self.t(torch.cat([a.sin(), a.cos()], 1)) + self.c(torch.cat([cov * known, known], 1)) \
                + self.y(torch.cat([y * use_y[:, None], use_y[:, None]], 1))
            h = self.inp(torch.cat([x, ctx, mask[:, None]], 1))
            skips = []
            for (r1, r2, at), pool in zip(self.down, self.pool):
                h = at(r2(r1(h, e), e))
                skips.append(h)
                h = pool(h)
            h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
            for (r1, r2, at), lift, s in zip(self.up, self.lift, reversed(skips)):
                if h.shape[-1] != s.shape[-1]:
                    h = F.interpolate(h, size=s.shape[-1], mode="nearest")
                h = lift(at(r2(r1(torch.cat([h, s], 1), e), e)))
            return self.out(h)

    return UNet()


def schedule(t):
    """Cosine schedule: (alpha, sigma) for t in [0, 1]."""
    import torch

    a = (t.clamp(0, 0.999) + 0.008) / 1.008 * math.pi / 2
    return torch.cos(a), torch.sin(a)


def diffusion_loss(net, x, mask, cov, known, y, use_y, t, noise):
    """v-prediction loss on the masked region only (the rest is given)."""
    al, si = (v[:, None, None] for v in schedule(t))
    xt, v = al * x + si * noise, al * noise - si * x
    m = mask[:, None]
    ctx = x * (1 - m)
    pred = net(xt * m + ctx, t, ctx, mask, cov, known, y, use_y)
    return (((pred - v) ** 2) * m).sum(dim=(1, 2)) / (8 * mask.sum(dim=1)).clamp(min=1)


def sample(net, ctx_beat, mask, cov, known, y, steps: int = 50, guidance: float = 1.0, generator=None):
    """DDIM: ctx_beat [B, 8, PAD] (the person's beat; only its unmasked part is seen) -> the beat with the region drawn."""
    import torch

    m = mask[:, None]
    ctx = ctx_beat * (1 - m)
    x = torch.randn(ctx.shape, device=ctx.device, generator=generator)
    one = torch.ones(len(ctx), device=ctx.device)
    ts = torch.linspace(0.999, 0.0, steps + 1, device=ctx.device)
    for k in range(steps):
        t = one * ts[k]
        al, si = schedule(ts[k])
        xt = x * m + ctx
        v = net(xt, t, ctx, mask, cov, known, y, one)
        if guidance != 1.0:
            v0 = net(xt, t, ctx, mask, cov, known, y, one * 0)
            v = v0 + guidance * (v - v0)
        x0, eps = al * x - si * v, si * x + al * v
        a2, s2 = schedule(ts[k + 1]) if k + 1 < steps else (torch.ones_like(al), torch.zeros_like(si))
        x = a2 * x0 + s2 * eps
    return x * m + ctx


# ------------------------------------------------------------------------------------------------ which part to redraw
QRS_CODES = {"LVH", "RVH", "SEHYP", "CRBBB", "CLBBB", "IRBBB", "ILBBB", "IVCD", "LAFB", "LPFB", "WPW", "IMI", "ASMI",
             "AMI", "ALMI", "ILMI", "LMI", "IPLMI", "IPMI", "PMI", "ABQRS", "QWAVE", "HVOLT", "LVOLT", "VCLVH"}
STT_CODES = {"STD_", "ISC_", "ISCAL", "ISCAN", "ISCAS", "ISCIL", "ISCIN", "ISCLA", "INJAL", "INJAS", "INJIL", "INJIN",
             "INJLA", "INVT", "NDT", "NST_", "NT_", "TAB_", "LOWT", "STE_", "DIG", "LNGQT", "ANEUR", "EL"}
P_CODES = {"1AVB", "LAO/LAE", "RAO/RAE", "LPR", "WPW"}


def abnormal_regions(codes: set) -> tuple[str, ...]:
    """The regions a person's labels are about. A QRS label takes the ST-T with it: a QRS that changes width or height
    moves and redraws the repolarisation after it (secondary ST-T changes)."""
    r = []
    if codes & P_CODES:
        r.append("P")
    if codes & QRS_CODES:
        r += ["QRS", "STT"]
    elif codes & STT_CODES:
        r.append("STT")
    return tuple(r)


SEGMENTS_OF = {"P": ("P",), "QRS": ("QRS",), "STT": ("ST", "T")}  # region -> compare.py's segments
