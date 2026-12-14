"""Do the wander-trained light models replace the served ones? Decided on PTB-XL fold 10 by a rule fixed beforehand.

Both 5-seed resnet1d_wang ensembles (served: trained without wander; candidate: trained with augment_wander) read the
fold-10 records through the serving path (500 Hz record -> io.ecg.model_window, raw), clean and with the held-out
wander of the gate-vs-harm test (one 0.15-0.4 Hz sinusoid in all leads at 0.5, 1, 2, 4 mV, added at 500 Hz; a form
training never used).

Rule (written before any result): adopt the candidate if
  1. clean macro AUC: candidate minus served >= -0.002 (paired bootstrap mean), and
  2. at 1 mV and at 2 mV of wander, the candidate's AUC drop from its own clean AUC is at most half the served one's.
"""
from __future__ import annotations

import glob
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LEVELS = (0.0, 0.5, 1.0, 2.0, 4.0)


def _inputs(args):
    """One record at every wander level, as the served light model reads it: [levels, 1000, 12]."""
    from .data.wfdb_lite import read_record
    from .io.ecg import ECG, model_window
    from .quality_calibrate import damage

    path, seed = args
    x = read_record(path)[0][:5000].astype(np.float64)
    out = []
    for lv in LEVELS:
        y = x if lv == 0 else damage(x, "wander_mV", lv, np.random.default_rng(seed))
        out.append(model_window(ECG(signal=y.astype(np.float32), fs=500.0, source="ptbxl"))[0])
    return np.stack(out)


def run(ptbxl_root: str | Path, runs_root: str, out: str | Path, workers: int = 4, limit: int | None = None,
        n_boot: int = 1000) -> dict:
    from . import metrics, results
    from .data.ptbxl import PTBXL
    from .infer import load_run, predict_logits

    out, t0 = Path(out), time.time()
    found = lambda pat: sorted({Path(p).parent.name: Path(p).parent for p in
                                glob.glob(f"{runs_root}/**/runs/{pat}/model.pt", recursive=True)}.values())
    served, cand = found("all_resnet1d_wang_s[0-9]"), found("all_resnet1d_wang_s[0-9]_wander")
    if len(served) != 5 or len(cand) != 5:
        raise SystemExit(f"need 5 + 5 runs, found {[r.name for r in served]} and {[r.name for r in cand]}")
    ds = PTBXL.load(ptbxl_root)
    y_all, classes = ds.labels("all")
    ck = load_run(served[0], "cpu")[1]
    y_all = y_all.reindex(columns=ck["classes"], fill_value=0)
    ids = y_all.index[ds.meta.loc[y_all.index, "strat_fold"].eq(10).values]
    if limit:
        ids = ids[:limit]
    y = y_all.loc[ids].to_numpy()
    with ProcessPoolExecutor(workers) as pool:
        x = np.stack(list(pool.map(_inputs, [(str(ds.root / ds.meta.at[i, "filename_hr"]), int(i)) for i in ids],
                                   chunksize=16)))  # [n, levels, 1000, 12]
    print(f"inputs ready: {x.shape} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    z = {}
    for name, runs in (("served", served), ("candidate", cand)):
        models = [load_run(r, "cpu") for r in runs]
        z[name] = np.stack([np.mean([predict_logits(m, c, x[:, k], d) for m, c, d in models], axis=0)
                            for k in range(len(LEVELS))])  # [levels, n, classes]
    auc = {name: [float(metrics.macro_auc(y, z[name][k])) for k in range(len(LEVELS))] for name in z}
    drop = {name: [auc[name][0] - a for a in auc[name]] for name in z}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metrics.macro_auc(y[i], z["candidate"][0][i]) - metrics.macro_auc(y[i], z["served"][0][i]))
    clean = {"difference": auc["candidate"][0] - auc["served"][0], "paired_mean": float(np.mean(diffs)),
             "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    k1, k2 = LEVELS.index(1.0), LEVELS.index(2.0)
    rule = {"clean_not_worse": clean["paired_mean"] >= -0.002,
            "wander_harm_halved_1mV": drop["candidate"][k1] <= 0.5 * drop["served"][k1],
            "wander_harm_halved_2mV": drop["candidate"][k2] <= 0.5 * drop["served"][k2]}
    report = {"levels_mV": list(LEVELS), "n": int(len(y)), "served_runs": [r.name for r in served],
              "candidate_runs": [r.name for r in cand], "macro_auc": auc, "auc_drop": drop, "clean": clean,
              "rule": rule, "adopt": all(rule.values()), "minutes": round((time.time() - t0) / 60, 1)}
    results.write(out, "wander_training", report)
    print(json.dumps({k: report[k] for k in ("macro_auc", "clean", "rule", "adopt")}, indent=1), flush=True)
    return report
