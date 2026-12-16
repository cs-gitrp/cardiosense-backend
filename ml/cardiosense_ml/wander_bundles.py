"""Baseline-wander routing in the served product: the wander-trained bundles, measured through the serving path.

On 15 Dec 2026 routing was adopted for the light model (wander_routing.json, PyTorch logits): an ECG whose wander
score is above tau = 0.3974 mV is read by the wander-trained resnet1d_wang x5 instead of the served one. This job builds
what the product needs for it, every number measured the way the API reads an upload (500 Hz ECG -> serving.py ->
the exported ONNX file), on PTB-XL folds 9 (every choice) and 10 (reports only), clean and with the held-out wander of
the earlier tests (one 0.15-0.4 Hz sinusoid in all leads, quality_calibrate.damage, seed = record id).

Rules, written 16 Dec 2026 before any of these numbers existed:

A. Light (adopted 15 Dec). ptbxl71-light-wander-v1 = the wander-trained x5, fitted on fold 9 like every bundle,
   serving ECGs the light bundle would read when serving.wander_mV > 0.3974. Check: through ONNX and the serving
   path, fold-10 macro AUC of served and routed light at every wander level reproduces wander_routing.json within
   0.002. If not, something differs between the test and the product: the job stops and nothing ships.

B. Combined (new candidate). ptbxl71-combined-wander-v1 = ECGFounder + the wander-trained x5 (ECGFounder unchanged).
   0. If the served combined bundle loses less than 0.01 macro AUC at 2 mV of wander on fold 10, routing is not
      needed there: not adopted (its band-pass already handles wander).
   1. tau: the smallest fold-9 quantile (0.50, 0.51, ... 1.00) of the clean wander score whose clean routed macro AUC
      is within 0.001 of the served one (same rule as 15 Dec).
   2. Adopt if on fold 10 (a) clean routed minus served macro AUC >= -0.002 (paired bootstrap mean, 1000 resamples)
      and (b) the routed AUC drop at 1 mV and at 2 mV is at most half the served drop.
   Macro AUC is that of the served probabilities: per-model per-statement temperatures fitted on fold 9 clean,
   calibrated probabilities averaged (diagnose.make_member_bundle).

Also reported, not deciding anything: wrong "likely" calls per ECG at every wander level, served and routed, with
each bundle's default conformal fit (miss rate 0.1, wrong-likely rate 0.005), so the product can say how far its
calls hold under wander.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .ort_session import ort_session

LEVELS = (0.0, 0.5, 1.0, 2.0, 4.0)
LIGHT_TAU = 0.3974  # wander_routing.json, chosen on fold 9 on 15 Dec 2026
LIGHT_EXPECTED = {"served": [0.9182891926116171, 0.8957863151948298, 0.8492632773968847, 0.7606525833457414,
                             0.6510312399903686],
                  "routed": [0.9165156410236052, 0.9109937777787106, 0.9098521492017502, 0.9076440005957078,
                             0.9042605617645544]}
REPRODUCE_TOL = 0.002
NEEDED_DROP_2MV = 0.01
DEFAULT_FIT = "0.1/0.005"
_W: dict = {}  # per worker process: ONNX sessions


def _init(onnx_paths: dict):
    _W.update({k: ort_session(v, threads=1) for k, v in onnx_paths.items()})


def _z(name: str, x: np.ndarray) -> np.ndarray:
    s = _W[name]
    return s.run(None, {s.get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]


def _record(args) -> dict:
    """Logits of every model and the wander score, for one record at every wander level: arrays [levels, ...]."""
    from . import serving
    from .data.wfdb_lite import read_record
    from .io.ecg import ECG
    from .quality_calibrate import damage

    path, seed = args
    x = read_record(path)[0][:5000].astype(np.float64)
    out = {"founder": [], "resnet": [], "resnet_wander": [], "wander_mV": []}
    for lv in LEVELS:
        y = x if lv == 0 else damage(x, "wander_mV", lv, np.random.default_rng(seed))
        ecg = ECG(signal=y.astype(np.float32), fs=500.0, source="ptbxl")
        xs = serving.scratch(ecg)[0]
        out["founder"].append(_z("founder", serving.ecgfounder(ecg)[0]))
        out["resnet"].append(_z("resnet", xs))
        out["resnet_wander"].append(_z("resnet_wander", xs))
        out["wander_mV"].append(serving.wander_mV(ecg))
    return {k: np.asarray(v) for k, v in out.items()}


def _probs(z: dict, temps: dict, members: list[str]) -> np.ndarray:
    """Served probabilities: each member's calibrated probabilities averaged. z[m]: [levels, n, classes]."""
    from .evaluate import sigmoid

    return np.mean([sigmoid(z[m] / temps[m]) for m in members], axis=0)


def _routed(served: np.ndarray, cand: np.ndarray, w: np.ndarray, tau: float):
    """served/cand [levels, n, classes], w [n, levels] -> routed probabilities [levels, n, classes], share routed."""
    use = (w.T > tau)[:, :, None]
    return np.where(use, cand, served), use.mean(axis=(1, 2))


def decide_combined(y9, p9_served, p9_cand, w9, y10, p10_served, p10_cand, w10, n_boot: int = 1000) -> dict:
    """Rule B (module docstring). p*: [levels, n, classes] served probabilities; w*: [n, levels] wander scores."""
    from . import metrics

    auc = lambda y, p: [float(metrics.macro_auc(y, p[k])) for k in range(len(LEVELS))]
    k1, k2 = LEVELS.index(1.0), LEVELS.index(2.0)
    served10 = auc(y10, p10_served)
    drop_served = [served10[0] - a for a in served10]
    out = {"served_fold10": served10, "served_drop": drop_served}
    if drop_served[k2] < NEEDED_DROP_2MV:
        return {**out, "needed": False, "adopt": False, "tau_mV": None,
                "reason": f"served combined loses {drop_served[k2]:.4f} < {NEEDED_DROP_2MV} at 2 mV"}
    served9 = float(metrics.macro_auc(y9, p9_served[0]))
    sweep = []
    for tau in sorted(set(np.round(np.quantile(w9[:, 0], np.linspace(0.5, 1.0, 51)), 4))):
        p, share = _routed(p9_served[:1], p9_cand[:1], w9[:, :1], tau)
        sweep.append({"tau_mV": float(tau), "clean_auc_fold9": float(metrics.macro_auc(y9, p[0])),
                      "routed_share_clean": float(share[0])})
    ok = [r for r in sweep if r["clean_auc_fold9"] >= served9 - 0.001]
    tau = min(r["tau_mV"] for r in ok) if ok else float("inf")
    p10, share = _routed(p10_served, p10_cand, w10, tau)
    routed10 = auc(y10, p10)
    drop_routed = [routed10[0] - a for a in routed10]
    rng, diffs = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y10), len(y10))
        diffs.append(metrics.macro_auc(y10[i], p10[0][i]) - metrics.macro_auc(y10[i], p10_served[0][i]))
    rule = {"clean_not_worse": float(np.mean(diffs)) >= -0.002,
            "wander_harm_halved_1mV": drop_routed[k1] <= 0.5 * drop_served[k1],
            "wander_harm_halved_2mV": drop_routed[k2] <= 0.5 * drop_served[k2]}
    return {**out, "needed": True, "tau_mV": None if not np.isfinite(tau) else float(tau),
            "served_fold9_clean": served9, "tau_sweep_fold9": sweep, "routed_fold10": routed10,
            "routed_drop": drop_routed, "routed_share_fold10": [float(s) for s in share],
            "clean_difference": {"paired_mean": float(np.mean(diffs)),
                                 "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]},
            "rule": rule, "adopt": bool(np.isfinite(tau)) and all(rule.values())}


def calls_under_wander(y, p_served, p_routed, fit_served: dict, fit_routed: dict, w, tau: float) -> dict:
    """Wrong / right "likely" calls per ECG at each wander level: served alone, and routed (each ECG with the fit of
    the bundle that reads it)."""
    from . import conformal

    rows = {"served": [], "routed": []}
    for k in range(len(LEVELS)):
        rows["served"].append(conformal.record_report(p_served[k], y, fit_served))
        use = w[:, k] > tau
        c = np.where(use[:, None], conformal.predict(p_routed[k], fit_routed), conformal.predict(p_served[k], fit_served))
        yb = np.asarray(y).astype(bool)
        rows["routed"].append({"wrong_likely_per_record": float(((c == conformal.PRESENT) & ~yb).sum(1).mean()),
                               "right_likely_per_record": float(((c == conformal.PRESENT) & yb).sum(1).mean()),
                               "cant_tell_per_record": float((c == conformal.UNSURE).sum(1).mean())})
    return rows


def run(ptbxl_root: str | Path, runs_root: str, out: str | Path, workers: int = 4, limit: int | None = None) -> dict:
    import pandas as pd
    import torch

    from . import results
    from .build_bundles import LIM_DATA, find_runs
    from .data.ptbxl import PTBXL
    from .diagnose import _label_temperatures, make_member_bundle
    from .export import export_founder_onnx, export_onnx, founder_parity
    from .io.ecg import ECG

    out, t0 = Path(out), time.time()
    runs = {"founder": find_runs(runs_root, "all_ecgfounder_s*"),
            "resnet": find_runs(runs_root, "all_resnet1d_wang_s[0-9]"),
            "resnet_wander": find_runs(runs_root, "all_resnet1d_wang_s[0-9]_wander")}
    if not runs["founder"] or len(runs["resnet"]) != 5 or len(runs["resnet_wander"]) != 5:
        raise SystemExit(f"need ECGFounder and 5 + 5 resnet runs, found { {k: [r.name for r in v] for k, v in runs.items()} }")
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    paths = {"founder": onnx_dir / "ecgfounder.onnx", "resnet": onnx_dir / "resnet1d_wang_x5.onnx",
             "resnet_wander": onnx_dir / "resnet1d_wang_x5_wander.onnx"}
    export_founder_onnx(runs["founder"], paths["founder"])
    export_onnx(runs["resnet"], paths["resnet"], logits=True)
    export_onnx(runs["resnet_wander"], paths["resnet_wander"], logits=True)

    ds = PTBXL.load(ptbxl_root)
    y_all, _ = ds.labels("all")
    classes = list(torch.load(runs["resnet"][0] / "model.pt", map_location="cpu", weights_only=False)["classes"])
    for r in runs["founder"] + runs["resnet_wander"]:
        if list(torch.load(r / "model.pt", map_location="cpu", weights_only=False)["classes"]) != classes:
            raise SystemExit(f"{r.name} has a different statement list")
    y_all = y_all.reindex(columns=classes, fill_value=0)
    ids = {f: y_all.index[ds.meta.loc[y_all.index, "strat_fold"].eq(f).values] for f in (9, 10)}
    if limit:
        ids = {f: v[:limit] for f, v in ids.items()}
    data = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({k: str(v) for k, v in paths.items()},)) as pool:
        for f in (9, 10):
            rec = list(pool.map(_record, [(str(ds.root / ds.meta.at[i, "filename_hr"]), int(i)) for i in ids[f]],
                                chunksize=8))
            z = {k: np.stack([r[k] for r in rec], axis=1) for k in ("founder", "resnet", "resnet_wander")}  # [L, n, C]
            data[f] = {"y": y_all.loc[ids[f]].to_numpy(), "z": z, "w": np.stack([r["wander_mV"] for r in rec])}
            print(f"fold {f}: {len(rec)} records ({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(out / "wander_logits.npz", val_ids=np.asarray(ids[9]), test_ids=np.asarray(ids[10]),
                        classes=np.asarray(classes), levels=np.asarray(LEVELS),
                        **{f"fold{f}_{k}": v for f in (9, 10) for k, v in
                           {**data[f]["z"], "y": data[f]["y"], "wander_mV": data[f]["w"]}.items()})

    # ONNX vs PyTorch on real serving-path inputs (8 test records, clean)
    from . import serving
    from .data.wfdb_lite import read_record
    from .infer import load_run, predict_logits

    sample = [ECG(signal=read_record(str(ds.root / ds.meta.at[i, "filename_hr"]))[0][:5000].astype(np.float32),
                  fs=500.0, source="ptbxl") for i in ids[10][:8]]
    xr = np.stack([serving.scratch(e)[0] for e in sample])
    parity = {"ecgfounder": founder_parity(paths["founder"], runs["founder"],
                                           np.stack([serving.ecgfounder(e)[0] for e in sample]))}
    for k in ("resnet", "resnet_wander"):
        ref = np.mean([predict_logits(m, ck, xr, d) for m, ck, d in (load_run(r, "cpu") for r in runs[k])], 0)
        parity[k] = {"max_abs_diff": float(np.abs(data[10]["z"][k][0][:8] - ref).max())}
    print("parity", parity, flush=True)
    if max(v["max_abs_diff"] for v in parity.values()) > 1e-3:
        raise SystemExit("ONNX does not match PyTorch")

    from . import conformal, metrics

    temps = {k: _label_temperatures(data[9]["z"][k][0], data[9]["y"]) for k in paths}
    p = {f: {"light": _probs(data[f]["z"], temps, ["resnet"]),
             "light_wander": _probs(data[f]["z"], temps, ["resnet_wander"]),
             "combined": _probs(data[f]["z"], temps, ["founder", "resnet"]),
             "combined_wander": _probs(data[f]["z"], temps, ["founder", "resnet_wander"])} for f in (9, 10)}
    y9, y10, w9, w10 = data[9]["y"], data[10]["y"], data[9]["w"], data[10]["w"]

    # A. the light routing, reproduced through the product's path
    light_routed, light_share = _routed(p[10]["light"], p[10]["light_wander"], w10, LIGHT_TAU)
    light = {"served": [float(metrics.macro_auc(y10, p[10]["light"][k])) for k in range(len(LEVELS))],
             "routed": [float(metrics.macro_auc(y10, light_routed[k])) for k in range(len(LEVELS))],
             "routed_share": [float(s) for s in light_share]}
    gap = max(abs(a - b) for key in ("served", "routed") for a, b in zip(light[key], LIGHT_EXPECTED[key]))
    light["max_gap_vs_15_dec"] = float(gap)
    light["reproduced"] = bool(gap <= REPRODUCE_TOL) and not limit  # a limited (smoke) run cannot reproduce it
    report_only = bool(limit)  # a smoke run builds the bundles anyway, to test the building; they never ship

    # B. the combined candidate, by its rule
    combined = decide_combined(y9, p[9]["combined"], p[9]["combined_wander"], w9,
                               y10, p[10]["combined"], p[10]["combined_wander"], w10)

    fits = {k: conformal.fit(p[9][k][0], y9, 0.1, 0.005) for k in p[9]}
    calls = {"light": calls_under_wander(y10, p[10]["light"], p[10]["light_wander"], fits["light"],
                                         fits["light_wander"], w10, LIGHT_TAU)}
    if combined.get("tau_mV") is not None:
        calls["combined"] = calls_under_wander(y10, p[10]["combined"], p[10]["combined_wander"], fits["combined"],
                                               fits["combined_wander"], w10, combined["tau_mV"])
    report = {"levels_mV": list(LEVELS), "n": {"fold9": int(len(y9)), "fold10": int(len(y10))}, "parity": parity,
              "runs": {k: [r.name for r in v] for k, v in runs.items()}, "light": light, "combined": combined,
              "calls_under_wander": calls,
              "wander_score_median_fold10": [float(np.median(w10[:, k])) for k in range(len(LEVELS))]}

    scp = pd.read_csv(Path(ds.root) / "scp_statements.csv", index_col=0)
    names = {k: v[:1].upper() + v[1:] for k, v in scp["description"].astype(str).to_dict().items()}
    k2 = LEVELS.index(2.0)
    spec = lambda key, name, prep, fs: dict(name=name, onnx=paths[key], prep=prep, fs=fs, max_seconds=10.0,
                                            accepts_missing=False, runs=[r.name for r in runs[key]],
                                            val_z=data[9]["z"][key][0], test_z=data[10]["z"][key][0])
    founder = spec("founder", "ecgfounder", "ecgfounder", 500)
    wander = spec("resnet_wander", "resnet1d_wang_x5_wander", "scratch", 100)
    common = dict(classes=classes, names=names, val_y=y9, test_y=y10, n_boot=500)
    built = {}
    if light["reproduced"] or report_only:
        built["ptbxl71-light-wander-v1"] = make_member_bundle(
            out / "ptbxl71-light-wander-v1", name="ptbxl71-light-wander", version="1.0.0", models=[wander],
            route={"score": "wander_mV", "above": LIGHT_TAU, "replaces": "ptbxl71-light",
                   "evidence": {"dataset": "PTB-XL fold 10, 2 mV of added wander", "auc_served": light["served"][k2],
                                "auc_routed": light["routed"][k2]}},
            limitations=[LIM_DATA, "Reads ECGs with baseline wander for the light model; trained with added wander."],
            notes="resnet1d_wang x5 trained with baseline wander; serves the light model's ECGs above the wander "
                  "threshold (wander_routing.json).", **common)
    if combined["adopt"] or (report_only and combined.get("tau_mV") is not None):
        built["ptbxl71-combined-wander-v1"] = make_member_bundle(
            out / "ptbxl71-combined-wander-v1", name="ptbxl71-combined-wander", version="1.0.0",
            models=[founder, wander],
            route={"score": "wander_mV", "above": combined["tau_mV"], "replaces": "ptbxl71-combined",
                   "evidence": {"dataset": "PTB-XL fold 10, 2 mV of added wander",
                                "auc_served": combined["served_fold10"][k2],
                                "auc_routed": combined["routed_fold10"][k2]}},
            limitations=[LIM_DATA, "Needs a full 12-lead recording of at least 10 s.",
                         "Reads ECGs with baseline wander for the combined model; its resnet part was trained with "
                         "added wander."],
            notes="ECGFounder + resnet1d_wang x5 trained with baseline wander; serves the combined model's ECGs above "
                  "the wander threshold (wander_bundles.json).", **common)
    report["built"] = {k: {"test": b["test"]["macro_auc"], "route": b["route"]} for k, b in built.items()}
    report["minutes"] = round((time.time() - t0) / 60, 1)
    results.write(out, "wander_bundles", report)
    print(json.dumps({"light": light, "combined": {k: combined.get(k) for k in
                                                   ("needed", "tau_mV", "rule", "adopt", "reason")},
                      "built": list(built)}, indent=1), flush=True)
    if not light["reproduced"] and not limit:
        raise SystemExit(f"light routing not reproduced through the serving path (gap {gap:.4f}): nothing ships")
    return report
