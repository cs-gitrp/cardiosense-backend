"""Training labels: GE 12SL global fiducials (PTB-XL+ 1.0.1), moved from 12SL's median beat into ours.

PTB-XL+ gives, for every PTB-XL record, 12SL's own median beat (1.2 s, 500 Hz) and the global fiducials P on/off,
QRS on/off, T on/off as times in ms inside that median beat (QRS_Dur = QRS_Off - QRS_On, QT = T_Off - QRS_On,
PR = QRS_On - P_On). Our median beat (beat.py) is aligned on our own R peak, so the fiducials are moved over by the
lag that best lines up the two median beats (normalised cross-correlation of their first differences, summed over
the 12 leads; 2 ms resolution). The intervals themselves never depend on this alignment: they are 12SL's numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .beat import LENGTH

PLUS = "https://physionet.org/files/ptb-xl-plus/1.0.1"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
FIDUCIALS = ("P_On_Global", "P_Off_Global", "QRS_On_Global", "QRS_Off_Global", "T_On_Global", "T_Off_Global")
INTERVALS = {"pr_ms": "PR_Int_Global", "qrs_ms": "QRS_Dur_Global", "qt_ms": "QT_Int_Global"}
MAX_LAG = 150  # samples (0.3 s): far more than any real offset between the two R references


def median_path(ecg_id: int, algo: str = "12sl") -> str:
    return f"median_beats/{algo}/{(int(ecg_id) // 1000) * 1000:05d}/{int(ecg_id):05d}_medians"


def parse_ge_header(text: str) -> tuple[np.ndarray, np.ndarray, int]:
    """PTB-XL+ median-beat headers: format 32, gain field 'G(B)/mV'. Returns gains, baselines, n_samples."""
    lines = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    n_samples = int(lines[0][3])
    gains, bases = [], []
    for p in lines[1:13]:
        if p[1] != "32":
            raise ValueError(f"unexpected format {p[1]}")
        g, b = p[2].split("/")[0].split("(")
        gains.append(float(g))
        bases.append(float(b.rstrip(")")))
    return np.asarray(gains), np.asarray(bases), n_samples


def decode_ge_median(hea_text: str, dat: bytes) -> np.ndarray:
    """[n_samples, 12] in mV. The stored values come out in microvolts (GE's 4.88 uV steps), hence /1000; the scale
    does not matter for the alignment (normalised correlation) and is checked against our beat in the data job."""
    gains, bases, n = parse_ge_header(hea_text)
    raw = np.frombuffer(dat, "<i4")[: n * 12].reshape(n, 12).astype(np.float64)
    return ((raw - bases) / gains / 1000.0).astype(np.float32)


def align(ours: np.ndarray, theirs: np.ndarray, max_lag: int = MAX_LAG) -> tuple[int, float]:
    """Lag L (samples) with ours[t] ~ theirs[t - L], and its normalised correlation (first differences, 12 leads).

    A fiducial at sample s of their median beat is at s + L in ours.
    """
    a = np.diff(np.asarray(ours, float), axis=0)
    b = np.diff(np.asarray(theirs, float), axis=0)
    a = a - a.mean(0)
    b = b - b.mean(0)
    best, best_lag = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1):
        lo, hi = max(0, lag), min(len(a), len(b) + lag)  # ours[lo:hi] against theirs[lo-lag:hi-lag]
        if hi - lo < 100:
            continue
        x, y = a[lo:hi], b[lo - lag: hi - lag]
        c = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12))
        if c > best:
            best, best_lag = c, lag
    return best_lag, best


def labels_in_our_frame(row: dict, lag: int) -> np.ndarray:
    """12SL fiducials (ms in their median beat) -> sample positions in our median beat; NaN when absent or outside."""
    out = np.full(len(FIDUCIALS), np.nan, np.float32)
    for i, k in enumerate(FIDUCIALS):
        v = row.get(k)
        if v is None or not np.isfinite(v):
            continue
        s = float(v) / 2.0 + lag  # 500 Hz: 2 ms per sample
        if 0 <= s < LENGTH:
            out[i] = s
    pr = row.get("PR_Int_Global", np.nan)
    if row.get("P_Found_Global", 1) == 0 or not (pr is not None and np.isfinite(pr) and pr > 0):
        out[0:2] = np.nan  # no P waves found or no PR reported: no P label (atrial fibrillation, flutter, ...)
    return out


def fetch(rel: str, dest: Path, timeout: int = 120, tries: int = 4) -> Path:
    """Download one PTB-XL+ file (cached)."""
    import time
    import urllib.request

    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            req = urllib.request.Request(f"{PLUS}/{rel}", headers=UA)
            data = urllib.request.urlopen(req, timeout=timeout).read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return dest
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
    return dest
