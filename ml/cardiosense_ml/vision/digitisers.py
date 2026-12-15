"""Turn each digitiser's raw output into our standard form, and say which part of each lead the paper showed.

Standard form: a [time, 12] float32 array in millivolts, at the true record's sampling rate and length, in the
product's lead order (`cardiosense_ml.io.ecg.LEADS`), with NaN wherever the digitiser recovered nothing.

Page layouts in PhysioNet ECG-Image-Database (Reyna et al., Physiol Meas 2026):

- D0 (PTB-XL) and D1 (Emory), "GE 3x4 + II": three rows of four 2.5 s columns, column k showing seconds 2.5k to
  2.5(k+1) of the 10 s recording (I/II/III, aVR/aVL/aVF, V1-V3, V4-V6), plus a 10 s lead II rhythm strip. Records are
  500 Hz x 10 s.
- D2 (Akershus thermal paper): two 6x1 pages per ECG at 50 mm/s, each lead printed for the whole 5 s record (1000 Hz):
  page 'l' = limb leads in Cabrera order (aVL, I, -aVR, II, aVF, III; -aVR is aVR upside down), page 'p' = V1-V6.

Tool conventions handled here:

- Open-ECG-Digitizer (Akershus) writes `<name>_timeseries_canonical.csv`: one column per lead (I..V6), microvolts,
  `target_num_samples` rows spanning the traced width of the page, NaN outside each lead's own column. Its
  `_canonicalize_lines` already multiplies a '-aVR' row by -1 and files it as aVR, so no second flip is applied.
- Oxford ECG-Digitiser writes, per lead, 2.5 s (a short lead) or 10 s (a lead whose mask spans more than half the page
  width, i.e. the rhythm strip) at 500 Hz, always starting at its own t = 0. A short lead belongs at its printed
  column in the GE layout; a 10 s lead spans the record.
"""
from __future__ import annotations

import numpy as np

from ..io.ecg import LEADS, canonical_lead

LIMB_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF")
CHEST_LEADS = ("V1", "V2", "V3", "V4", "V5", "V6")
GE_3X4_COLUMNS = (("I", "II", "III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))
GE_COLUMN_SECONDS = 2.5
GE_RHYTHM_LEADS = ("II",)
CABRERA_LIMB_PAGE = ("aVL", "I", "-aVR", "II", "aVF", "III")

SOURCES = {
    "D0": {"layout": "3x4", "fs": 500, "n": 5000, "dataset": "PTB-XL"},
    "D1": {"layout": "3x4", "fs": 500, "n": 5000, "dataset": "Emory"},
    "D2": {"layout": "6x1", "fs": 1000, "n": 5000, "dataset": "Akershus"},
}
OXFORD_FS = 500  # config.FREQUENCY in the Oxford tool


def column_of(lead: str) -> int:
    for k, col in enumerate(GE_3X4_COLUMNS):
        if lead in col:
            return k
    raise KeyError(lead)


def printed_mask(layout: str, n: int, fs: float) -> np.ndarray:
    """[n, 12] bool: True where the page shows that lead at that time."""
    m = np.zeros((n, 12), dtype=bool)
    if layout == "3x4":
        w = int(round(GE_COLUMN_SECONDS * fs))
        for k, col in enumerate(GE_3X4_COLUMNS):
            for lead in col:
                m[k * w: min((k + 1) * w, n), LEADS.index(lead)] = True
        for lead in GE_RHYTHM_LEADS:
            m[: min(int(round(4 * GE_COLUMN_SECONDS * fs)), n), LEADS.index(lead)] = True
    elif layout == "6x1":
        m[:, :] = True
    else:
        raise ValueError(f"unknown layout {layout!r}")
    return m


def resample_nan(x: np.ndarray, n_out: int) -> np.ndarray:
    """Linear resampling along axis 0 of a [m, L] array whose samples span the same time as the output.

    Output samples that fall between two finite input samples are interpolated; any that touch a NaN stay NaN, so
    'not recovered' is never filled in.
    """
    x = np.asarray(x, dtype=np.float64)
    m = x.shape[0]
    if m == n_out:
        return x.copy()
    if m < 2:
        return np.full((n_out, x.shape[1]), np.nan)
    pos = np.linspace(0, m - 1, n_out)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, m - 1)
    f = (pos - lo)[:, None]
    with np.errstate(invalid="ignore"):
        y = x[lo] * (1 - f) + x[hi] * f  # NaN in either neighbour propagates...
    return np.where(f == 0, x[lo], y)    # ...except on an input sample itself


def from_open_ecg(canonical_uv: np.ndarray | None, n: int, leads_on_page: tuple[str, ...] | None = None
                  ) -> np.ndarray | None:
    """Open-ECG-Digitizer canonical output ([m, 12] uV, LEADS order) -> [n, 12] mV.

    leads_on_page: keep only these leads (a 6x1 page holds six; anything else the tool wrote is ignored).
    Returns None when the tool wrote nothing usable (no finite sample at all).
    """
    if canonical_uv is None:
        return None
    x = np.asarray(canonical_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(f"expected [m, 12], got {x.shape}")
    x = resample_nan(x, n) / 1000.0
    if leads_on_page is not None:
        keep = [LEADS.index(canonical_lead(l)) for l in leads_on_page]
        drop = [j for j in range(12) if j not in keep]
        x[:, drop] = np.nan
    if not np.isfinite(x).any():
        return None
    return x.astype(np.float32)


def combine_pages(pages: dict[str, np.ndarray | None]) -> np.ndarray | None:
    """D2: merge the limb page ('l') and chest page ('p') of one ECG, each already in standard form."""
    parts = [p for p in pages.values() if p is not None]
    if not parts:
        return None
    out = np.full(parts[0].shape, np.nan, np.float32)
    for page, x in pages.items():
        if x is None:
            continue
        leads = LIMB_LEADS if page == "l" else CHEST_LEADS
        for lead in leads:
            j = LEADS.index(lead)
            out[:, j] = x[:, j]
    return out


def from_oxford(leads: dict[str, np.ndarray], n: int, fs: float, layout: str = "3x4") -> np.ndarray | None:
    """Oxford per-lead vectors ({lead: 500 Hz mV}, each starting at its own t = 0) -> [n, 12] mV at fs."""
    if layout != "3x4":
        raise ValueError("the Oxford tool only reads the 3x4 + rhythm strip layout")
    out = np.full((n, 12), np.nan, np.float64)
    for name, v in leads.items():
        lead = canonical_lead(name)
        if lead is None:
            continue
        v = np.asarray(v, dtype=np.float64)
        seconds = v.size / OXFORD_FS
        start_s = 0.0 if seconds > 2 * GE_COLUMN_SECONDS else column_of(lead) * GE_COLUMN_SECONDS
        n_seg = int(round(seconds * fs))
        seg = resample_nan(v[:, None], n_seg)[:, 0]
        a = int(round(start_s * fs))
        b = min(a + n_seg, n)
        if b > a:
            out[a:b, LEADS.index(lead)] = seg[: b - a]
    if not np.isfinite(out).any():
        return None
    return out.astype(np.float32)
