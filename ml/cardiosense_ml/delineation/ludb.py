"""LUDB 1.0.1 (Lobachevsky University ECG database, ODC-By): an independent, expert-annotated test set.

200 ten-second 12-lead ECGs at 500 Hz; cardiologists marked P, QRS and T onsets, peaks and offsets in every lead.
Never used for training or for choosing anything: it is read once, at the end.

Units: the 1.0.1 headers give each lead its own gain so that every lead spans exactly 1 "mV" peak to peak, which breaks
the relation between leads (II = I + III fails by 44-190%). The stored integers minus the header baseline do satisfy
Einthoven's law (to 0-2%) and span 0.7-2.8 thousand units per lead, i.e. microvolts, so we read (raw - baseline) / 1000.

Reference boundaries, per beat and then per record: for each of our R peaks, the QRS containing it in every lead;
global QRS onset = earliest onset over leads, offset = latest offset (the usual definition of global boundaries, as
for the CSE database and the 12SL-style global measurements); P onset = earliest onset of the P wave before that QRS;
T offset = latest offset of the T wave after it. The record's reference is the median over beats of each boundary
relative to its R peak, which is exactly where the boundary sits in the median beat aligned on those R peaks.
A secondary reference uses the median lead instead of the earliest/latest (suffix _med): twelve independently
annotated leads make earliest-onset/latest-offset wide (LUDB QRS often 110-140 ms where 12SL says about 90 ms).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .beat import FS, POST, PRE

EXT = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")
MIN_LEADS = {"qrs": 6, "p": 3, "t": 3}


def read_signal(base: str | Path) -> np.ndarray:
    """[5000, 12] mV in standard lead order (see the module note on units)."""
    from ..data.wfdb_lite import read_header

    base = Path(base)
    h = read_header(base.with_suffix(".hea"))
    if [x.lower() for x in h.leads] != list(EXT) or int(h.fs) != FS:
        raise ValueError(f"unexpected LUDB layout in {base}")
    raw = np.fromfile(base.with_suffix(".dat"), "<i2").reshape(-1, 12).astype(np.float64)
    return ((raw - np.asarray(h.baselines, np.float64)) / 1000.0).astype(np.float32)


def parse_waves(samples, symbols) -> list[tuple[str, float, float, float]]:
    """WFDB '(' wave ')' triplets -> [(wave, onset, peak, offset)]; a missing onset/offset is NaN."""
    waves = []
    n = len(symbols)
    for i, s in enumerate(symbols):
        if s in ("p", "N", "t"):
            on = float(samples[i - 1]) if i > 0 and symbols[i - 1] == "(" else np.nan
            off = float(samples[i + 1]) if i + 1 < n and symbols[i + 1] == ")" else np.nan
            waves.append((s, on, float(samples[i]), off))
    return waves


def read_waves(base: str | Path) -> dict[str, list]:
    import wfdb

    out = {}
    for e in EXT:
        a = wfdb.rdann(str(base), e)
        out[e] = parse_waves(list(a.sample), list(a.symbol))
    return out


def beat_reference(waves: dict[str, list], r: int, fs: int = FS) -> dict:
    """Global boundaries (absolute samples) for the beat whose R peak is r; NaN where too few leads annotate it."""
    slack = int(0.03 * fs)
    q_on, q_off, p_on, t_off = [], [], [], []
    for e in EXT:
        qrs = [w for w in waves[e] if w[0] == "N" and np.isfinite(w[1]) and np.isfinite(w[3])
               and w[1] - slack <= r <= w[3] + slack]
        if not qrs:
            continue
        _, on, _, off = qrs[0]
        q_on.append(on)
        q_off.append(off)
        ps = [w for w in waves[e] if w[0] == "p" and np.isfinite(w[1]) and np.isfinite(w[3])
              and on - 0.5 * fs <= w[1] and w[3] <= on + 2]
        if ps:
            p_on.append(max(ps, key=lambda w: w[1])[1])  # the P wave closest before this QRS
        ts = [w for w in waves[e] if w[0] == "t" and np.isfinite(w[1]) and np.isfinite(w[3])
              and w[1] >= off - 2 and w[3] <= r + 0.9 * fs]
        if ts:
            t_off.append(min(ts, key=lambda w: w[1])[3])  # the first T wave after it
    g = lambda vals, f, k: float(f(vals)) if len(vals) >= MIN_LEADS[k] else np.nan
    out = {"p_on": g(p_on, min, "p"), "qrs_on": g(q_on, min, "qrs"), "qrs_off": g(q_off, max, "qrs"),
           "t_off": g(t_off, max, "t"), "n_leads_qrs": len(q_on)}
    # secondary definition: the median lead (less sensitive to one lead annotated early or late)
    for k, v, kk in (("p_on", p_on, "p"), ("qrs_on", q_on, "qrs"), ("qrs_off", q_off, "qrs"), ("t_off", t_off, "t")):
        out[f"{k}_med"] = g(v, np.median, kk)
    return out


def record_reference(waves: dict[str, list], r_peaks: np.ndarray, n_samples: int, fs: int = FS) -> dict:
    """Median over annotated beats of each global boundary, in ms from R; plus beat counts."""
    keep = r_peaks[(r_peaks - PRE >= 0) & (r_peaks + POST <= n_samples)]  # the beats in our median beat
    rel = {k: [] for k in ("p_on", "qrs_on", "qrs_off", "t_off", "p_on_med", "qrs_on_med", "qrs_off_med", "t_off_med")}
    for r in keep:
        b = beat_reference(waves, int(r), fs)
        for k in rel:
            if np.isfinite(b[k]):
                rel[k].append((b[k] - r) * 1000.0 / fs)
    out = {k: (float(np.median(v)) if v else np.nan) for k, v in rel.items()}
    out.update({f"n_beats_{k}": len(v) for k, v in rel.items()})
    return out
