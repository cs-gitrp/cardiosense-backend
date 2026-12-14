"""Build the delineation training set on Kaggle: our median beat for every PTB-XL record, 12SL labels in its frame.

Fold discipline: 12SL median beats (needed only to move the fiducials into our frame) are downloaded for folds 1-9
only. Fold 10 gets no boundary labels (its 12SL fiducials sit in 12sl_global.csv but nothing reads them for
training or any choice); it is scored later on 12SL's *intervals*, exactly like measure_eval.py.
"""
from __future__ import annotations

import glob
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import results
from ..data.ptbxl import PTBXL
from ..data.wfdb_lite import read_record
from .beat import LENGTH, prepare
from .labels import FIDUCIALS, align, decode_ge_median, fetch, labels_in_our_frame, median_path

KEEP_12SL = list(FIDUCIALS) + ["P_Found_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_Int_Global",
                               "RR_Mean_Global", "R_AxisFrontal_Global"]
KEEP_UNIG = ["PR_Int_Global", "QRS_Dur_Global", "QT_Int_Global", "RR_Mean_Global", "QRS_AxisFront_Global",
             "P_Found_Global"]


def _features(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sl = pd.read_csv(fetch("features/12sl_features.csv", cache / "12sl_features.csv", timeout=600)).set_index("ecg_id")
    ug = pd.read_csv(fetch("features/unig_features.csv", cache / "unig_features.csv", timeout=600)).set_index("ecg_id")
    return sl[KEEP_12SL], ug[KEEP_UNIG]


def ge_source(fold: int, ecg_id: int, cache: Path) -> str | None:
    """Where the 12SL median beat for a record is cached; None for fold 10 (never labelled, never downloaded)."""
    return str(Path(cache) / median_path(ecg_id)) if int(fold) <= 9 else None


def _work(args):
    path, ecg_id, ge_dir, row = args
    out = {"ecg_id": ecg_id, "ok": False, "lag": 0, "corr": np.nan, "scale": np.nan,
           "labels": np.full(len(FIDUCIALS), np.nan, np.float32), "beat": None, "rr_s": np.nan, "n_beats": 0}
    try:
        p = prepare(read_record(path)[0], 500)
    except Exception as e:
        out["reason"] = repr(e)[:80]
        return out
    if not p["ok"]:
        out["reason"] = p["reason"]
        return out
    out.update(ok=True, beat=p["beat"].astype(np.float16), rr_s=p["rr_s"], n_beats=p["n_beats"])
    if ge_dir is not None:
        hea, dat = Path(ge_dir + ".hea"), Path(ge_dir + ".dat")
        if hea.exists() and dat.exists():
            ge = decode_ge_median(hea.read_text(), dat.read_bytes())
            lag, corr = align(p["beat"], ge)
            out.update(lag=lag, corr=corr, labels=labels_in_our_frame(row, lag),
                       scale=float(np.abs(p["beat"]).max() / max(np.abs(ge).max(), 1e-6)))
    return out


def build(out: str | Path, cache: str | Path = "/kaggle/temp/plus", workers: int = 4, threads: int = 24,
          limit: int | None = None) -> None:
    out, cache = Path(out), Path(cache)
    ds = PTBXL.load(Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    sl, ug = _features(cache)
    meta = ds.meta[ds.meta.index.isin(sl.index)]
    if limit:
        meta = meta.groupby("strat_fold", group_keys=False).head(limit)
    ids = meta.index.to_numpy()
    folds = meta["strat_fold"].to_numpy()
    need = [i for i, f in zip(ids, folds) if f <= 9]  # never fold 10
    print(f"records {len(ids)}; downloading 12SL median beats for {len(need)} (folds 1-9)", flush=True)

    def dl(i):
        rel = median_path(i)
        try:
            fetch(rel + ".hea", cache / (rel + ".hea"))
            fetch(rel + ".dat", cache / (rel + ".dat"))
            return 0
        except Exception:
            return 1

    with ThreadPoolExecutor(threads) as pool:
        failed = sum(pool.map(dl, need))
    print(f"download failures: {failed}", flush=True)
    jobs = []
    for i, f in zip(ids, folds):
        ge = ge_source(f, i, cache)
        jobs.append((str(ds.root / ds.meta.at[i, "filename_hr"]), int(i), ge, sl.loc[i].to_dict()))
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(_work, jobs, chunksize=32))
    ok = np.array([r["ok"] for r in res])
    beats = np.zeros((len(res), LENGTH, 12), np.float16)
    for k, r in enumerate(res):
        if r["ok"]:
            beats[k] = r["beat"]
    arr = lambda key, dt=np.float32: np.array([r[key] for r in res], dt)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "delin_data.npz", ecg_id=ids.astype(np.int32), fold=folds.astype(np.int8), ok=ok, beat=beats,
             rr_s=arr("rr_s"), n_beats=arr("n_beats", np.int16), lag=arr("lag", np.int16), corr=arr("corr"),
             scale=arr("scale"), labels=np.stack([r["labels"] for r in res]).astype(np.float32))
    sl.loc[ids].to_csv(out / "12sl_global.csv")
    ug.reindex(ids).to_csv(out / "unig_global.csv")
    corr, lab = arr("corr"), np.stack([r["labels"] for r in res])
    tr = (folds <= 9) & ok
    summary = {
        "records": int(len(ids)), "median_beat_ok": int(ok.sum()), "download_failures": int(failed),
        "failures": dict(pd.Series([r.get("reason", "") for r in res if not r["ok"]]).value_counts().head(10)),
        "alignment_corr_quantiles_folds_1_9": {q: float(np.nanquantile(corr[tr], q)) for q in (0.01, 0.05, 0.1, 0.25, 0.5)},
        "lag_quantiles_folds_1_9": {q: float(np.nanquantile(arr("lag")[tr], q)) for q in (0.01, 0.5, 0.99)},
        "unit_ratio_ours_over_12sl_median": float(np.nanmedian(arr("scale")[tr])),
        "labels_present_folds_1_9": {k: int(np.isfinite(lab[tr, j]).sum()) for j, k in enumerate(FIDUCIALS)},
        "fold_10_labels": int(np.isfinite(lab[folds == 10]).sum()),
    }
    results.write(out, "delin_data", summary)
    print(json.dumps(summary, indent=1, default=str), flush=True)
