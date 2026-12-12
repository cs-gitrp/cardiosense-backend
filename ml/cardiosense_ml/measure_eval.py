"""Tune measurement settings on PTB-XL folds 1-8 against GE 12SL (PTB-XL+), then report on fold 10."""
from __future__ import annotations

import glob
import itertools
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots, results
from .data.ptbxl import PTBXL
from .data.wfdb_lite import read_record
from .measure import measure

REF_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/12sl_features.csv"
REF_COLS = {"heart_rate_bpm": "HR", "pr_ms": "PR_Int_Global", "qrs_ms": "QRS_Dur_Global", "qt_ms": "QT_Int_Global",
            "qrs_axis_deg": "R_AxisFrontal_Global"}
TOL = {"heart_rate_bpm": 5, "pr_ms": 20, "qrs_ms": 10, "qt_ms": 20, "qrs_axis_deg": 15}


def _one(args):
    path, params = args
    try:
        return measure(read_record(path)[0], 500, params)
    except Exception as e:  # keep going; count failures
        return {"ok": False, "reason": repr(e)[:80]}


def _errors(meas: list[dict], ref: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, (_, r) in zip(meas, ref.iterrows()):
        row = {}
        for k, col in REF_COLS.items():
            a, b = m.get(k, np.nan) if m.get("ok") else np.nan, r[col]
            e = a - b
            if k == "qrs_axis_deg" and np.isfinite(e):
                e = (e + 180) % 360 - 180
            row[k] = e
        rows.append(row)
    return pd.DataFrame(rows)


def run(out: str, n_tune: int = 600, workers: int = 4) -> None:
    out = Path(out)
    ds = PTBXL.load(Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    ref_file = Path("/kaggle/temp/12sl_features.csv")
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    if not ref_file.exists():
        req = urllib.request.Request(REF_URL, headers={"User-Agent": "Mozilla/5.0"})
        ref_file.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    ref = pd.read_csv(ref_file).set_index("ecg_id")
    ref["HR"] = 60000.0 / ref["RR_Mean_Global"]
    ids = [i for i in ds.meta.index if i in ref.index]
    folds = ds.meta.loc[ids, "strat_fold"]
    rng = np.random.default_rng(0)
    tune_ids = list(rng.choice([i for i in ids if folds[i] <= 8], n_tune, replace=False))
    test_ids = [i for i in ids if folds[i] == 10]
    paths = lambda sel: [str(ds.root / ds.meta.at[i, "filename_hr"]) for i in sel]

    grid = [{"qrs_thr": q, "t_method": "tangent"} for q in (0.04, 0.06, 0.08, 0.10, 0.12)] + \
           [{"qrs_thr": q, "t_method": "threshold", "t_frac": f} for q, f in itertools.product((0.06, 0.08, 0.10), (0.05, 0.10, 0.20))]
    scores = []
    with ProcessPoolExecutor(workers) as pool:
        for prm in grid:
            meas = list(pool.map(_one, [(p, prm) for p in paths(tune_ids)], chunksize=16))
            err = _errors(meas, ref.loc[tune_ids]).abs()
            score = float((err[["pr_ms", "qrs_ms", "qt_ms"]].median() / pd.Series({"pr_ms": 20, "qrs_ms": 10, "qt_ms": 20})).sum())
            scores.append({"params": prm, "score": score, "median_abs": err.median().round(1).to_dict()})
            print("tune", prm, round(score, 3), err.median().round(1).to_dict(), flush=True)
        best = min(scores, key=lambda s: s["score"])["params"]
        meas = list(pool.map(_one, [(p, best) for p in paths(test_ids)], chunksize=16))
    err = _errors(meas, ref.loc[test_ids])
    summary = {}
    for k in REF_COLS:
        e = err[k].dropna()
        summary[k] = {"n": int(len(e)), "median_abs_error": float(e.abs().median()), "mean_error": float(e.mean()),
                      "sd": float(e.std()), "within_tolerance": float((e.abs() <= TOL[k]).mean()), "tolerance": TOL[k]}
    fails = sum(1 for m in meas if not m.get("ok"))
    import matplotlib.pyplot as plt
    fig_dir = out / "figures" / "measurements"
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.2))
    for ax, k in zip(axes, REF_COLS):
        refv = ref.loc[test_ids, REF_COLS[k]].to_numpy()
        e = err[k].to_numpy()
        ok = np.isfinite(e) & np.isfinite(refv)
        ax.scatter(refv[ok] + e[ok] / 2, e[ok], s=2, alpha=0.3)
        md, sd = np.nanmean(e), np.nanstd(e)
        for yv in (md, md - 1.96 * sd, md + 1.96 * sd):
            ax.axhline(yv, ls="--", lw=0.8, color="C3")
        ax.set(title=k.replace("_", " "), xlabel="mean of the two", ylabel="ours - 12SL")
    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("Bland-Altman: CardioSense measurements vs GE 12SL on PTB-XL fold 10")
    plots._save(fig, fig_dir, "bland_altman")
    results.write(out, "measurements_vs_12sl", {
        "reference": "GE 12SL global measurements (PTB-XL+ 1.0.1)", "tuned_on": f"{n_tune} records, folds 1-8",
        "reported_on": f"fold 10, {len(test_ids)} records", "chosen_params": best, "grid": scores,
        "failures": fails, "errors": summary,
    })
    print("best", best, {k: round(v["median_abs_error"], 1) for k, v in summary.items()}, "failures", fails, flush=True)
