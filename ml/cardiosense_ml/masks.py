"""Lead-presence masks: train models that know which leads (and which seconds of each lead) actually have data.

A mask is [time, 12] of 0/1. The model input becomes [signal * mask, mask] (24 channels), so a missing stretch is
"absent", never a flat line the model could mistake for disease.

Scenarios (also used to evaluate):
  full      all 12 leads, whole record
  print3x4  a digitised GE-style printout: I/II/III for 0-2.5 s, aVR/aVL/aVF 2.5-5 s, V1-V3 5-7.5 s, V4-V6
            7.5-10 s, plus lead II for the full 10 s (rhythm strip)
  limb6     the six limb leads only
  lead1     lead I only (watch ECGs)
  nochest   chest leads missing (same as limb6, kept as an alias in reports)
  random    each lead kept with probability 0.5 (at least one)
"""
from __future__ import annotations

import numpy as np

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
EVAL_SCENARIOS = ("full", "print3x4", "limb6", "lead1")


def scenario_mask(name: str, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    m = np.zeros((n, 12), np.float32)
    if name == "full":
        m[:] = 1
    elif name == "print3x4":
        q = n / 4
        for col, leads in enumerate((("I", "II", "III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))):
            a, b = int(round(col * q)), int(round((col + 1) * q))
            for lead in leads:
                m[a:b, LEADS.index(lead)] = 1
        m[:, LEADS.index("II")] = 1  # rhythm strip
    elif name in ("limb6", "nochest"):
        m[:, :6] = 1
    elif name == "lead1":
        m[:, 0] = 1
    elif name == "random":
        rng = rng or np.random.default_rng()
        keep = rng.random(12) < 0.5
        if not keep.any():
            keep[rng.integers(12)] = True
        m[:, keep] = 1
    else:
        raise ValueError(f"unknown mask scenario {name}")
    return m


def training_mask(n: int, rng: np.random.Generator, p_masked: float = 0.6) -> np.ndarray:
    """Mixture for training: full records 40% of the time, else one of the missing-data patterns."""
    if rng.random() >= p_masked:
        return scenario_mask("full", n)
    return scenario_mask(rng.choice(["print3x4", "print3x4", "limb6", "lead1", "random"]), n, rng)


def apply(x_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """x_norm [time, 12] already scaled; returns [time, 24] = signal*mask, mask."""
    return np.concatenate([x_norm * mask, mask], axis=1).astype(np.float32)


def mask_from_nan(x: np.ndarray) -> np.ndarray:
    """For real inputs: a lead sample is present where it is a finite number."""
    return np.isfinite(x).astype(np.float32)
