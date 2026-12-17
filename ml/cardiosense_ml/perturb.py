"""Break it yourself: damage a demo ECG on purpose and read it through the normal product path.

The damage functions are the ones the quality gate was calibrated with (quality_calibrate.damage, 12 Dec 2026) and
the limb-electrode swaps the swap check was validated with (reversal.swap), so what a person sees when they drag a
slider is what the evaluations measured. Deterministic for a given seed.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .io.ecg import ECG, LEADS

LIMITS = {"white_noise_mV": 1.0, "mains_50hz_mV": 1.0, "emg_burst_mV": 1.0, "wander_mV": 4.0}
SWAPS = ("LA-RA", "RA-LL", "LA-LL")


class PerturbError(ValueError):
    pass


def check_spec(spec: dict) -> dict:
    """Validated copy of a damage request: levels in mV within LIMITS, lead names from LEADS, a known swap."""
    out: dict = {}
    for k, hi in LIMITS.items():
        v = float(spec.get(k) or 0)
        if not (0 <= v <= hi):
            raise PerturbError(f"{k} must be between 0 and {hi:g} mV.")
        if v:
            out[k] = v
    for k in ("leads_off", "leads_missing"):
        leads = list(spec.get(k) or [])
        bad = [l for l in leads if l not in LEADS]
        if bad:
            raise PerturbError(f"{k}: unknown leads {', '.join(map(str, bad))}.")
        if leads:
            out[k] = sorted(set(leads), key=LEADS.index)
    swap = spec.get("swap")
    if swap:
        if swap not in SWAPS:
            raise PerturbError(f"swap must be one of {', '.join(SWAPS)}.")
        out["swap"] = swap
    if len(out.get("leads_missing", [])) == 12:
        raise PerturbError("At least one lead must stay recorded.")
    return out


def apply(ecg: ECG, spec: dict, seed: int = 0) -> tuple[ECG, dict]:
    """The damaged recording and the validated spec. Damage is added at 500 Hz, the rate it was calibrated at."""
    from . import quality_calibrate as qc
    from .io.ecg import resample
    from .reversal import swap as do_swap

    s = check_spec(spec)
    x = np.array(ecg.signal if ecg.fs == qc.FS else resample(ecg, float(qc.FS)), dtype=float)
    rng = np.random.default_rng(seed)
    if "swap" in s:
        x = do_swap(x, s["swap"])
    for k in ("white_noise_mV", "mains_50hz_mV", "emg_burst_mV", "wander_mV"):
        if k in s:
            x = qc.damage(x, k, s[k], rng)
    for lead in s.get("leads_off", []):
        x[:, LEADS.index(lead)] = 0.0
    for lead in s.get("leads_missing", []):
        x[:, LEADS.index(lead)] = np.nan
    notes = list(ecg.notes)
    return replace(ecg, signal=x.astype(np.float32), fs=float(qc.FS), notes=notes, source="perturbed demo"), s
