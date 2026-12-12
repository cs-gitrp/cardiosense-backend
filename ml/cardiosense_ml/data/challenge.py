"""PhysioNet/CinC Challenge 2020-2021 format (CPSC, Georgia, Chapman-Shaoxing, Ningbo, ...): external test sets.

Each record has a .hea with '# Age:', '# Sex:' and '# Dx:' (SNOMED CT codes). We map the SNOMED codes that have a
clean PTB-XL statement equivalent, following the Challenge's own dx_mapping (codes it scores as the same diagnosis
are merged). Signals are resampled to 100 Hz and cut/padded to 10 s for the 100 Hz models.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .wfdb_lite import read_record

# PTB-XL statement -> SNOMED CT codes (Challenge 2021 dx_mapping_scored.csv; merged codes listed together)
PTBXL_TO_SNOMED: dict[str, tuple[str, ...]] = {
    "AFIB": ("164889003",),
    "AFLT": ("164890007",),
    "1AVB": ("270492004",),
    "CRBBB": ("713427006", "59118001"),
    "CLBBB": ("733534002", "164909002"),
    "IRBBB": ("713426002",),
    "LAFB": ("445118002",),
    "IVCD": ("698252002",),
    "SR": ("426783006",),
    "SBRAD": ("426177001",),
    "STACH": ("427084000",),
    "SARRH": ("427393009",),
    "PAC": ("284470004", "63593006"),
    "PVC": ("427172004", "17338001"),
    "PACE": ("10370003",),
    "LVOLT": ("251146004",),
    "LNGQT": ("111975006",),
    "LPR": ("164947007",),
    "INVT": ("59931005",),
}

LEAD_ORDER = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def parse_comments(hea: Path) -> dict:
    out = {"age": np.nan, "sex": None, "dx": ()}
    for line in hea.read_text(errors="ignore").splitlines():
        if not line.startswith("#"):
            continue
        key, _, val = line[1:].partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "age":
            try:
                out["age"] = float(val)
            except ValueError:
                pass
        elif key == "sex":
            out["sex"] = val.lower()[:1] or None
        elif key == "dx":
            out["dx"] = tuple(v.strip() for v in val.split(",") if v.strip())
    return out


def resample(sig: np.ndarray, fs_in: float, fs_out: int = 100) -> np.ndarray:
    from scipy.signal import resample_poly

    if int(fs_in) == fs_out:
        return sig
    g = np.gcd(int(fs_in), fs_out)
    return resample_poly(sig, fs_out // g, int(fs_in) // g, axis=0).astype(np.float32)


def load_dataset(root: str | Path, name: str, seconds: int = 10, fs_out: int = 100, limit: int | None = None):
    """Return X [n, seconds*fs_out, 12] (mV), Y [n, len(PTBXL_TO_SNOMED)], info rows."""
    heas = sorted(Path(root).rglob("*.hea"))
    if limit:
        heas = heas[:limit]
    labels = list(PTBXL_TO_SNOMED)
    n_out = seconds * fs_out
    xs, ys, info = [], [], []
    for h in heas:
        try:
            sig, hdr = read_record(h.with_suffix(""))
        except Exception:
            continue
        if hdr.n_leads != 12:
            continue
        order = [ [l.upper() for l in hdr.leads].index(l) for l in LEAD_ORDER ] if set(l.upper() for l in hdr.leads) >= set(LEAD_ORDER) else list(range(12))
        sig = resample(sig[:, order], hdr.fs, fs_out)
        if sig.shape[0] < n_out:
            sig = np.pad(sig, ((0, n_out - sig.shape[0]), (0, 0)))
        c = parse_comments(h)
        xs.append(sig[:n_out].astype(np.float16))
        ys.append([int(any(code in c["dx"] for code in PTBXL_TO_SNOMED[lab])) for lab in labels])
        info.append({"dataset": name, "record": h.stem, "age": c["age"], "sex": c["sex"], "fs": hdr.fs,
                     "seconds": round(hdr.n_samples / hdr.fs, 1)})
    return np.stack(xs), np.asarray(ys, np.int8), info
