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


def _inputs_scored(args):
    """Like _inputs, plus the wander score of each version (measured at 500 Hz, as the product would)."""
    from .data.wfdb_lite import read_record
    from .io.ecg import ECG, model_window
    from .quality_calibrate import damage
    from .serving import wander_score

    path, seed = args
    x = read_record(path)[0][:5000].astype(np.float64)
    xs, ws = [], []
    for lv in LEVELS:
        y = x if lv == 0 else damage(x, "wander_mV", lv, np.random.default_rng(seed))
        xs.append(model_window(ECG(signal=y.astype(np.float32), fs=500.0, source="ptbxl"))[0])
        ws.append(wander_score(y, 500.0))
    return np.stack(xs), np.array(ws)


def run_routing(ptbxl_root: str | Path, runs_root: str, out: str | Path, workers: int = 4, n_boot: int = 1000) -> dict:
    """Route to the wander-trained models when the wander score exceeds tau (chosen on fold 9). Rule, fixed before
    the result: adopt if on fold 10 (1) clean routed AUC >= served - 0.002 (paired bootstrap mean) and (2) the routed
    AUC drop at 1 mV and 2 mV is at most half the served one. tau: the smallest value on fold 9 whose clean routed AUC
    is within 0.001 of served (so clean recordings are protected first)."""
    from . import metrics, results
    from .data.ptbxl import PTBXL
    from .infer import load_run, predict_logits

    out, t0 = Path(out), time.time()
    found = lambda pat: sorted({Path(p).parent.name: Path(p).parent for p in
                                glob.glob(f"{runs_root}/**/runs/{pat}/model.pt", recursive=True)}.values())
    served, cand = found("all_resnet1d_wang_s[0-9]"), found("all_resnet1d_wang_s[0-9]_wander")
    if len(served) != 5 or len(cand) != 5:
        raise SystemExit(f"need 5 + 5 runs, found {len(served)} and {len(cand)}")
    ds = PTBXL.load(ptbxl_root)
    y_all, _ = ds.labels("all")
    y_all = y_all.reindex(columns=load_run(served[0], "cpu")[1]["classes"], fill_value=0)
    models = {n: [load_run(r, "cpu") for r in rs] for n, rs in (("served", served), ("candidate", cand))}
    data = {}
    for f in (9, 10):
        ids = y_all.index[ds.meta.loc[y_all.index, "strat_fold"].eq(f).values]
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(_inputs_scored, [(str(ds.root / ds.meta.at[i, "filename_hr"]), int(i)) for i in ids],
                                chunksize=16))
        x, w = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])  # [n, levels, ...], [n, levels]
        z = {n: np.stack([np.mean([predict_logits(m, c, x[:, k], d) for m, c, d in ms], axis=0)
                          for k in range(len(LEVELS))]) for n, ms in models.items()}
        data[f] = {"y": y_all.loc[ids].to_numpy(), "w": w, "z": z}
        print(f"fold {f}: {len(ids)} records ({(time.time() - t0) / 60:.1f} min)", flush=True)

    def routed(d, tau, k):
        use = (d["w"][:, k] > tau)[:, None]
        return np.where(use, d["z"]["candidate"][k], d["z"]["served"][k]), float(use.mean())

    d9 = data[9]
    served9 = metrics.macro_auc(d9["y"], d9["z"]["served"][0])
    grid = sorted(set(np.round(np.quantile(d9["w"][:, 0], np.linspace(0.5, 1.0, 51)), 4)))
    sweep = []
    for tau in grid:
        auc = metrics.macro_auc(d9["y"], routed(d9, tau, 0)[0])
        sweep.append({"tau_mV": float(tau), "clean_auc_fold9": float(auc), "routed_share_clean": routed(d9, tau, 0)[1]})
    ok = [r for r in sweep if r["clean_auc_fold9"] >= served9 - 0.001]
    tau = min(r["tau_mV"] for r in ok) if ok else float("inf")
    d = data[10]
    auc = {"served": [], "routed": [], "routed_share": []}
    for k in range(len(LEVELS)):
        auc["served"].append(float(metrics.macro_auc(d["y"], d["z"]["served"][k])))
        zr, share = routed(d, tau, k)
        auc["routed"].append(float(metrics.macro_auc(d["y"], zr)))
        auc["routed_share"].append(share)
    rng = np.random.default_rng(0)
    zr0 = routed(d, tau, 0)[0]
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d["y"]), len(d["y"]))
        diffs.append(metrics.macro_auc(d["y"][i], zr0[i]) - metrics.macro_auc(d["y"][i], d["z"]["served"][0][i]))
    drop = {n: [auc[n][0] - a for a in auc[n]] for n in ("served", "routed")}
    k1, k2 = LEVELS.index(1.0), LEVELS.index(2.0)
    rule = {"clean_not_worse": float(np.mean(diffs)) >= -0.002,
            "wander_harm_halved_1mV": drop["routed"][k1] <= 0.5 * drop["served"][k1],
            "wander_harm_halved_2mV": drop["routed"][k2] <= 0.5 * drop["served"][k2]}
    report = {"levels_mV": list(LEVELS), "tau_mV": tau, "tau_sweep_fold9": sweep, "fold10": auc, "auc_drop": drop,
              "clean_difference": {"paired_mean": float(np.mean(diffs)),
                                   "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]},
              "wander_score_by_level_fold10": [float(np.median(d["w"][:, k])) for k in range(len(LEVELS))],
              "rule": rule, "adopt": all(rule.values()), "minutes": round((time.time() - t0) / 60, 1)}
    results.write(out, "wander_routing", report)
    print(json.dumps({k: report[k] for k in ("tau_mV", "fold10", "clean_difference", "rule", "adopt")}, indent=1), flush=True)
    return report
