"""Validate the signal-quality gate on PTB-XL fold 10 (500 Hz).

1. False alarms: verdict on records with no noise note from PTB-XL's technicians.
2. Agreement: verdict on records the technicians flagged (electrode problems, static/burst noise, baseline drift).
3. Detection: the same clean records after controlled damage (leads off, noise, clipping, baseline wander, pacing-like
   spikes), at graded severity. Output: results/quality_gate.json and figures/quality/.
"""
from __future__ import annotations

import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots, results
from .data.ptbxl import PTBXL
from .data.wfdb_lite import read_record
from .measure import quality

FS = 500
DAMAGE = {
    "leads_off_1": lambda x, r: _flat(x, r, 1),
    "leads_off_3": lambda x, r: _flat(x, r, 3),
    "leads_off_6": lambda x, r: _flat(x, r, 6),
    "noise_0.1mV": lambda x, r: x + r.normal(0, 0.1, x.shape),
    "noise_0.3mV": lambda x, r: x + r.normal(0, 0.3, x.shape),
    "noise_1mV": lambda x, r: x + r.normal(0, 1.0, x.shape),
    "clipped_50pct": lambda x, r: np.clip(x, *np.percentile(x, [25, 75])),
    "wander_1mV": lambda x, r: x + 1.0 * np.sin(2 * np.pi * 0.3 * np.arange(len(x)) / FS)[:, None],
    "wander_3mV": lambda x, r: x + 3.0 * np.sin(2 * np.pi * 0.3 * np.arange(len(x)) / FS)[:, None],
}


def _flat(x, r, k):
    y = x.copy()
    y[:, r.choice(12, k, replace=False)] = 0.0
    return y


def _job(args):
    path, seed = args
    x = read_record(path)[0][:5000].astype(np.float64)
    rng = np.random.default_rng(seed)
    out = {"clean": quality(x, FS)["verdict"]}
    for name, fn in DAMAGE.items():
        out[name] = quality(fn(x, rng), FS)["verdict"]
    return out


def run(out: str, workers: int = 4) -> dict:
    out = Path(out)
    ds = PTBXL.load(Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    m = ds.meta[ds.meta.strat_fold == 10]
    notes = ["electrodes_problems", "static_noise", "burst_noise", "baseline_drift"]
    flagged = m[notes].notna().any(axis=1)
    paths = [str(ds.root / f) for f in m.filename_hr]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_job, [(p, i) for i, p in enumerate(paths)], chunksize=16))
    df = pd.DataFrame(rows, index=m.index)
    rate = lambda s, v: float((s == v).mean())
    clean_ok = df.loc[~flagged.values]
    report = {
        "n_test": int(len(df)), "n_flagged_by_technicians": int(flagged.sum()),
        "false_alarm_unreadable_on_unflagged": rate(clean_ok["clean"], "unreadable"),
        "any_problem_on_unflagged": float((clean_ok["clean"] != "good").mean()),
        "by_technician_note": {
            n: {"n": int(m[n].notna().sum()),
                "unreadable": rate(df.loc[m[n].notna().values, "clean"], "unreadable"),
                "any_problem": float((df.loc[m[n].notna().values, "clean"] != "good").mean())}
            for n in notes
        },
        "detection_on_damage": {
            k: {"unreadable": rate(clean_ok[k], "unreadable"), "any_problem": float((clean_ok[k] != "good").mean())}
            for k in DAMAGE
        },
    }
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    names = ["clean"] + list(DAMAGE)
    any_p = [report["any_problem_on_unflagged"]] + [report["detection_on_damage"][k]["any_problem"] for k in DAMAGE]
    unread = [report["false_alarm_unreadable_on_unflagged"]] + [report["detection_on_damage"][k]["unreadable"] for k in DAMAGE]
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, any_p, 0.4, label="flagged (any problem)")
    ax.bar(xs + 0.2, unread, 0.4, label="refused (unreadable)")
    ax.set_xticks(xs, names, rotation=40, ha="right")
    ax.set(ylabel="share of ECGs", title=f"Quality gate on PTB-XL fold 10 (n={len(clean_ok)} unflagged)")
    ax.legend()
    plots._save(fig, out / "figures" / "quality", "quality_gate")
    results.write(out, "quality_gate", report)
    print(report, flush=True)
    return report
