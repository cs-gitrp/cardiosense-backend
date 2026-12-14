"""External validation of the served product: hospitals in other countries, read exactly as uploads are.

Each record (CinC 2020/2021 format: Georgia US, CPSC 2018 China, Chapman-Shaoxing and Ningbo China) is read by the
input layer at its own sampling rate, routed by the Registry to the bundle that can read it (combined, light or
partial), and given the full reading (quality gate, calls). No retraining, no tuning on these data.

Per dataset and mapped statement (PTBXL_TO_SNOMED, at least `min_pos` cases): AUC with a bootstrap CI over the
records the product answered, and over all records (probabilities from the routed bundle even where the gate
declined, so declining cannot flatter the numbers); how often and why it declined; and, for the calls, wrong "likely"
and missed findings per record over the mapped statements only.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_W: dict = {}


def _init(bundle_dirs: list[str]):
    from .diagnose import Registry

    _W["reg"] = Registry(bundle_dirs)


def _one(args):
    hea, codes = args
    from .data.challenge import PTBXL_TO_SNOMED, parse_comments
    from .io.readers import read_ecg

    hea = Path(hea)
    try:
        files = {hea.name: hea.read_bytes()}
        for ext in (".mat", ".dat"):
            f = hea.with_suffix(ext)
            if f.exists():
                files[f.name] = f.read_bytes()
        ecg = read_ecg(files)
    except Exception as e:
        return {"record": hea.stem, "error": f"read: {type(e).__name__}"}
    dx = parse_comments(hea)["dx"]
    y = [int(any(c in dx for c in PTBXL_TO_SNOMED[lab])) for lab in codes]
    reg = _W["reg"]
    m = reg.pick(ecg)
    try:
        p, _ = m.probabilities(ecg)
    except Exception as e:
        return {"record": hea.stem, "error": f"model: {type(e).__name__}", "y": y}
    r = m(ecg)
    calls = {s["code"]: s["call"] for s in r.get("statements", [])}
    return {"record": hea.stem, "y": y, "p": p.astype(np.float32), "bundle": m.bundle["name"], "status": r["status"],
            "reason": r.get("reason"), "calls": [calls.get(c) for c in codes],
            "seconds": round(ecg.seconds, 1), "fs": ecg.fs}


def run(bundle_dirs: list[str | Path], datasets: dict[str, Path], out: str | Path, per_dataset: int = 3000,
        min_pos: int = 25, n_boot: int = 500, workers: int = 4, seed: int = 0) -> dict:
    from . import metrics, plots, results
    from .data.challenge import PTBXL_TO_SNOMED
    from .diagnose import Diagnoser

    out = Path(out)
    t0 = time.time()
    classes = [s["code"] for s in Diagnoser(bundle_dirs[0]).bundle["statements"]]
    codes = [lab for lab in PTBXL_TO_SNOMED if lab in classes]
    col = [classes.index(c) for c in codes]
    report = {"bundles": [Path(b).name for b in bundle_dirs], "statements": codes, "per_dataset_sample": per_dataset,
              "datasets": {}}
    rng = np.random.default_rng(seed)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=([str(b) for b in bundle_dirs],)) as pool:
        for name, root in datasets.items():
            heas = sorted(Path(root).rglob("*.hea"))
            if per_dataset and len(heas) > per_dataset:
                heas = [heas[i] for i in sorted(rng.choice(len(heas), per_dataset, replace=False))]
            res = list(pool.map(_one, [(str(h), codes) for h in heas], chunksize=8))
            ok = [r for r in res if "p" in r]
            errors = {}
            for r in res:
                if "error" in r:
                    errors[r["error"]] = errors.get(r["error"], 0) + 1
            if not ok:
                report["datasets"][name] = {"n_files": len(heas), "errors": errors}
                continue
            y = np.array([r["y"] for r in ok])
            p = np.stack([r["p"] for r in ok])[:, col]
            answered = np.array([r["status"] != "refused" for r in ok])
            per, rows = {}, []
            for k, lab in enumerate(codes):
                pos = int(y[:, k].sum())
                if pos < min_pos or pos == len(y):
                    continue
                auc_all = metrics.binary_report(y[:, k], p[:, k])["auc"]
                ya, pa = y[answered, k], p[answered, k]
                auc_ans = metrics.binary_report(ya, pa)["auc"] if 0 < ya.sum() < len(ya) else None
                ci = metrics.bootstrap_ci(lambda a, b: metrics.binary_report(a, b)["auc"], ya, pa, n=n_boot) \
                    if auc_ans is not None else None
                per[lab] = {"n_pos": pos, "auc_answered": auc_ans, "ci95": ci, "auc_all_records": auc_all}
                if auc_ans is not None:
                    rows.append((f"{lab} (n={pos})", auc_ans, ci["low"], ci["high"]))
            calls = np.array([r["calls"] for r in ok], dtype=object)[answered]
            ya = y[answered].astype(bool)
            wrong = float(np.mean([sum(1 for c, t in zip(cs, ts) if c == "likely" and not t) for cs, ts in zip(calls, ya)])) if len(ya) else None
            missed = float(np.mean([sum(1 for c, t in zip(cs, ts) if c == "unlikely" and t) for cs, ts in zip(calls, ya)])) if len(ya) else None
            reasons = {}
            for r in ok:
                if r["status"] == "refused":
                    key = (r["reason"] or "")[:70]
                    reasons[key] = reasons.get(key, 0) + 1
            aucs = [v["auc_answered"] for v in per.values() if v["auc_answered"] is not None]
            report["datasets"][name] = {
                "n_files": len(heas), "n_read": len(ok), "read_errors": errors,
                "answered": float(answered.mean()), "declined_reasons": reasons,
                "bundles_used": {b: sum(1 for r in ok if r["bundle"] == b) for b in {r["bundle"] for r in ok}},
                "macro_auc_answered": float(np.mean(aucs)) if aucs else None,
                "macro_auc_all_records": float(np.mean([v["auc_all_records"] for v in per.values()])) if per else None,
                "wrong_likely_per_record_mapped": wrong, "missed_per_record_mapped": missed,
                "median_seconds": float(np.median([r["seconds"] for r in ok])),
                "statements": per}
            if rows:
                plots.forest(rows, out / "figures" / "external", f"served_{name}", xlabel="AUC (no retraining)")
            d = report["datasets"][name]
            print(f"{name}: read {len(ok)}/{len(heas)}, answered {d['answered']:.1%}, macro AUC answered "
                  f"{d['macro_auc_answered']} all {d['macro_auc_all_records']} ({(time.time() - t0) / 60:.0f} min)",
                  flush=True)
    results.write(out, "external_served", report)
    return report
