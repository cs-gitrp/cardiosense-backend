"""Minimal WFDB reader for PTB-XL-style records (format 16, one .dat per record).

PTB-XL, CPSC, Georgia and the other PhysioNet ECG sets we use store 12 leads as
interleaved little-endian int16 ("format 16"). Reading them directly keeps the
data path dependency-free and fast on Kaggle; anything else goes through wfdb.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Header:
    record: str
    n_leads: int
    fs: float
    n_samples: int
    leads: tuple[str, ...]
    gains: tuple[float, ...]
    baselines: tuple[int, ...]
    formats: tuple[str, ...]
    file: str = ""
    byte_offset: int = 0


def read_header(path: str | Path) -> Header:
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    first = lines[0].split()
    record, n_leads = first[0], int(first[1])
    fs = float(first[2].split("/")[0]) if len(first) > 2 else 250.0
    n_samples = int(first[3]) if len(first) > 3 else 0
    leads, gains, baselines, formats = [], [], [], []
    files, offsets = [], []
    for ln in lines[1 : 1 + n_leads]:
        parts = ln.split()
        files.append(parts[0])
        fmt = parts[1].split("x")[0].split(":")[0]
        offsets.append(int(fmt.split("+")[1]) if "+" in fmt else 0)  # e.g. "16+24": format 16 after a 24-byte .mat header
        formats.append(fmt.split("+")[0])
        gain_field = parts[2] if len(parts) > 2 else "200"
        g = gain_field.split("/")[0]
        base = 0
        if "(" in g:
            g, rest = g.split("(", 1)
            base = int(rest.rstrip(")"))
        gains.append(float(g) if float(g) != 0 else 200.0)
        if len(parts) > 4 and "(" not in gain_field:
            base = int(parts[4])
        baselines.append(base)
        leads.append(parts[-1])
    return Header(record, n_leads, fs, n_samples, tuple(leads), tuple(gains), tuple(baselines), tuple(formats),
                  files[0] if files else "", offsets[0] if offsets else 0)


def read_record(base_path: str | Path) -> tuple[np.ndarray, Header]:
    """Return (signal in mV, shape [n_samples, n_leads], header)."""
    base = Path(base_path)
    hdr = read_header(base.with_suffix(".hea"))
    if set(hdr.formats) != {"16"}:
        import wfdb  # only needed for unusual formats

        sig, _ = wfdb.rdsamp(str(base))
        return sig.astype(np.float32), hdr
    data_file = base.parent / hdr.file if hdr.file else base.with_suffix(".dat")
    raw = np.fromfile(data_file, dtype="<i2", offset=hdr.byte_offset)
    raw = raw[: (raw.size // hdr.n_leads) * hdr.n_leads].reshape(-1, hdr.n_leads)
    sig = (raw.astype(np.float32) - np.asarray(hdr.baselines, np.float32)) / np.asarray(hdr.gains, np.float32)
    return sig, hdr
