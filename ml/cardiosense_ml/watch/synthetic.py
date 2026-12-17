"""Synthetic single-lead strips with known beats, for tests and demos (never for training or reported numbers).

A beat is a sum of Gaussians (P, Q, R, S, T). Extra beats follow textbook timing: a ventricular extra beat (PVC)
comes early with no P wave, a wide QRS and a large opposite T, then a full compensatory pause; an atrial extra beat
(PAC) comes early with an odd P wave and a normal QRS, and the rhythm resets after it. Atrial fibrillation: irregular
RR, no P waves, small 5-7 Hz fibrillatory waves.
"""
from __future__ import annotations

import numpy as np

_NORMAL = ((0.12, -0.16, 0.025), (-0.10, -0.025, 0.010), (1.0, 0.0, 0.011), (-0.25, 0.028, 0.010),
           (0.28, 0.26, 0.050))
_PVC = ((0.0, 0.0, 1.0), (1.3, 0.0, 0.035), (-0.55, 0.30, 0.070))
_PAC_P = (-0.08, -0.13, 0.020)


def _wave(t, parts):
    return sum(a * np.exp(-0.5 * ((t - mu) / sd) ** 2) for a, mu, sd in parts if a)


def strip(fs: float = 512.0, seconds: float = 30.0, hr: float = 70.0, pvc: tuple[int, ...] = (),
          pac: tuple[int, ...] = (), af: bool = False, noise_mv: float = 0.0, burst: tuple[float, float] | None = None,
          gain: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(signal mV, R sample positions, labels N/S/V). pvc/pac: indices of beats that are extra beats.
    burst: (start s, end s) of heavy motion noise (3 mV)."""
    rng = np.random.default_rng(seed)
    n = int(round(fs * seconds))
    t = np.arange(n) / fs
    rr = 60.0 / hr
    times, labels = [], []
    cur, i = 0.4, 0
    while cur < seconds - 0.4:
        lab = "V" if i in pvc else "S" if i in pac else "N"
        times.append(cur)
        labels.append(lab)
        if af:
            nxt = rr * rng.uniform(0.55, 1.45)
        elif i + 1 in pvc:
            nxt = 0.6 * rr
        elif i + 1 in pac:
            nxt = 0.68 * rr
        elif lab == "V":
            nxt = 1.4 * rr  # compensatory: early + pause = 2 RR
        else:
            nxt = rr
        cur += nxt
        i += 1
    x = np.zeros(n)
    for tk, lab in zip(times, labels):
        local = t - tk
        near = np.abs(local) < 0.8
        if lab == "V":
            x[near] += _wave(local[near], _PVC)
        else:
            parts = list(_NORMAL)
            if af:
                parts[0] = (0.0, 0, 1)
            elif lab == "S":
                parts[0] = _PAC_P
            x[near] += _wave(local[near], parts)
    if af:
        f = rng.uniform(5, 7)
        x += 0.05 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * (1 + 0.3 * np.sin(2 * np.pi * 0.3 * t))
    x += 0.05 * np.sin(2 * np.pi * 0.2 * t)  # breathing
    if noise_mv:
        x += rng.normal(0, noise_mv, n)
    if burst:
        a, b = int(burst[0] * fs), int(burst[1] * fs)
        x[a:b] += rng.normal(0, 1.0, b - a) + 2.0 * np.sin(2 * np.pi * 1.3 * t[a:b])
    return gain * x, np.round(np.asarray(times) * fs).astype(int), labels


def apple_csv(x_mv: np.ndarray, fs: float = 512.0, date: str = "2026-12-01 10:00:00 +0530",
              classification: str = "Sinus Rhythm", version: str = "2", device: str = "Watch7,1",
              name: str = "Jane Example") -> str:
    """An Apple Health ECG CSV exactly as the Health app exports it (English locale)."""
    head = [f"Name,{name}", 'Date of Birth,"Jan 1, 1980"', f"Recorded Date,{date}", f"Classification,{classification}",
            "Symptoms,", f"Software Version,{version}", f'Device,"{device}"', f"Sample Rate,{fs:g} hertz", "",
            "Lead,Lead I", "Unit,µV", ""]
    return "\n".join(head + [f"{v * 1000:.3f}" for v in x_mv]) + "\n"
