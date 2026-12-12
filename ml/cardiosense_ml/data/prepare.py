"""Build model-ready PTB-XL arrays once (run on Kaggle), verified against PTB-XL's SHA256SUMS.

Writes to <out>/:
  X100.npy   float16 [n, 1000, 12]  millivolts at 100 Hz (models trained from scratch)
  X500f.npy  float16 [n, 5000, 12]  500 Hz, ECGFounder preprocessing (notch 50 Hz, 0.67-40 Hz band-pass,
                                    median baseline removal, z-score over the whole record)
  meta.csv   one row per record, same order: ids, folds, demographics, quality fields, labels per task (JSON)
  manifest.json  dataset version, counts, checksum result
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ptbxl import PTBXL, TASKS
from .wfdb_lite import read_record

QUALITY_COLS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]


def ecgfounder_preprocess(sig: np.ndarray, fs: int = 500) -> np.ndarray:
    """ECGFounder dataset.py/util.py preprocessing for one record [time, leads] -> [time, leads]."""
    from scipy.signal import butter, filtfilt, iirnotch, medfilt

    x = np.nan_to_num(sig.T.astype(np.float64))
    b, a = iirnotch(50, 30, fs)
    x = filtfilt(b, a, x, axis=1)
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    x = filtfilt(b, a, x, axis=1)
    k = int(0.4 * fs) + 1
    k += (k % 2 == 0)
    x = x - np.stack([medfilt(c, kernel_size=k) for c in x])
    x = (x - x.mean()) / (x.std() + 1e-8)
    return x.T.astype(np.float32)


def _sha_table(root: Path) -> dict[str, str]:
    f = root / "SHA256SUMS.txt"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[1].lstrip("*")] = parts[0]
    return out


def prepare(data: str | Path, out: str | Path, with_500: bool = True, workers: int = 4) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    ds = PTBXL.load(data)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = list(ds.meta.index)
    sha = _sha_table(ds.root)
    bad: list[str] = []

    def check(rel: str) -> None:
        if not sha:
            return
        for ext in (".dat", ".hea"):
            want = sha.get(rel + ext)
            if want and hashlib.sha256((ds.root / (rel + ext)).read_bytes()).hexdigest() != want:
                bad.append(rel + ext)

    x100 = np.lib.format.open_memmap(out / "X100.npy", mode="w+", dtype=np.float16, shape=(len(ids), 1000, 12))
    for i, e in enumerate(ids):
        rel = ds.meta.at[e, "filename_lr"]
        check(rel)
        x100[i] = read_record(ds.root / rel)[0][:1000]
    x100.flush()

    if with_500:
        x500 = np.lib.format.open_memmap(out / "X500f.npy", mode="w+", dtype=np.float16, shape=(len(ids), 5000, 12))
        rels = [ds.meta.at[e, "filename_hr"] for e in ids]
        for rel in rels:
            check(rel)
        with ProcessPoolExecutor(workers) as pool:
            for i, arr in enumerate(pool.map(_load_500, [str(ds.root / r) for r in rels], chunksize=64)):
                x500[i] = arr
        x500.flush()

    meta = ds.meta.loc[ids, ["patient_id", "strat_fold", "age", "sex", "height", "weight", "site", "device"]
                       + [c for c in QUALITY_COLS if c in ds.meta]].copy()
    classes_by_task = {}
    for task in TASKS:
        y, classes_by_task[task] = ds.labels(task)
        cols = np.asarray(y.columns)
        lab = {e: cols[row.astype(bool)].tolist() for e, row in zip(y.index, y.to_numpy())}
        meta[f"labels_{task}"] = [json.dumps(lab.get(e, [])) for e in ids]
    meta["legacy_binary"] = ds.legacy_binary().reindex(ids).fillna(-1).astype(int).values
    meta.reset_index().to_csv(out / "meta.csv", index=False)

    manifest = {
        "dataset": "PTB-XL", "version": ds.version, "records": len(ids), "patients": int(ds.meta.patient_id.nunique()),
        "checksums_available": bool(sha), "checksum_failures": bad,
        "classes": classes_by_task,
        "x500": "ECGFounder preprocessing" if with_500 else None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _load_500(path: str) -> np.ndarray:
    sig = read_record(path)[0][:5000]
    return ecgfounder_preprocess(sig).astype(np.float16)
