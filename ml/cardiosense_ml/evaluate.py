"""Turn training runs into final, citable numbers and figures.

For each (task, arch) group of runs: average logits across seeds (deep ensemble), choose a calibration method on
the validation fold only (none / one temperature / one temperature per label), then report on the test fold:
macro AUC with a bootstrap CI, per-label AUC, calibration (pooled ECE, mean per-label ECE, Brier), results by sex
and age band, and figures. Fold 10 is read here for the first time.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, plots, results


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One temperature minimising validation NLL (golden-section search on log T)."""
    def nll(log_t):
        p = np.clip(sigmoid(logits / np.exp(log_t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    lo, hi = np.log(0.2), np.log(10.0)
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(60):
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    return float(np.exp((lo + hi) / 2))


def calibrators(val_logits, val_y):
    t_global = fit_temperature(val_logits.ravel(), val_y.ravel())
    t_label = np.array([fit_temperature(val_logits[:, j], val_y[:, j]) if 0 < val_y[:, j].sum() < len(val_y) else 1.0
                        for j in range(val_y.shape[1])])
    return {
        "none": lambda z: sigmoid(z),
        "temperature": lambda z: sigmoid(z / t_global),
        "temperature_per_label": lambda z: sigmoid(z / t_label),
    }, {"temperature": t_global, "temperature_per_label": t_label.tolist()}


def label_ece(y, p):
    vals = [metrics.ece(y[:, j], p[:, j]) for j in range(y.shape[1]) if y[:, j].sum() > 0]
    return float(np.mean(vals))


def model_key(cfg: dict) -> tuple[str, str]:
    """(task, model name). Runs with the same key are seeds of one model and are ensembled together; a
    lead-presence-aware ("masked") model is a different model from the plain one of the same architecture."""
    name = cfg["arch"] + ("_masked" if cfg.get("masked") else "") + (f"_{cfg['tag']}" if cfg.get("tag") else "")
    return cfg["task"], name


def load_runs(run_dirs: list[Path]) -> dict:
    groups = defaultdict(list)
    for d in run_dirs:
        s = json.loads((d / "summary.json").read_text())
        groups[model_key(s["config"])].append((s, np.load(d / "predictions.npz")))
    for key, members in groups.items():
        names = [s["run"] for s, _ in members]
        if len(set(names)) != len(names):  # the same run attached twice would count one seed twice
            raise ValueError(f"{key}: duplicate runs {sorted(n for n in names if names.count(n) > 1)}")
    return groups


def evaluate(runs_root: str | Path, meta_csv: str | Path, out: str | Path, n_boot: int = 1000) -> list[dict]:
    runs_root, out = Path(runs_root), Path(out)
    meta = pd.read_csv(meta_csv).set_index("ecg_id")
    run_dirs = sorted(p.parent for p in runs_root.rglob("summary.json"))
    reports = []
    for (task, arch), members in sorted(load_runs(run_dirs).items()):
        z0 = members[0][1]
        classes = [str(c) for c in z0["classes"]]
        for _, z in members:
            assert np.array_equal(z["test_ids"], z0["test_ids"]), "runs disagree on the test records"
            assert sorted(z.files) == sorted(z0.files), "runs disagree on what they predicted"
        vy, ty, ids = z0["val_y"], z0["test_y"], z0["test_ids"]
        vz = np.mean([z["val_logits"] for _, z in members], axis=0)
        tz = np.mean([z["test_logits"] for _, z in members], axis=0)
        cal, params = calibrators(vz, vy)
        val_scores = {k: label_ece(vy, f(vz)) for k, f in cal.items()}
        chosen = min(val_scores, key=val_scores.get)
        p_test = cal[chosen](tz)
        single = [metrics.macro_auc(ty, z["test_logits"]) for _, z in members]

        name = f"ptbxl_{task}_{arch}" + (f"_ens{len(members)}" if len(members) > 1 else "")
        fig_dir = out / "figures" / name
        auc = metrics.macro_auc(ty, p_test)
        ci = metrics.bootstrap_ci(metrics.macro_auc, ty, p_test, n=n_boot)
        per_label = metrics.per_label_auc(ty, p_test, classes)

        sub = {}
        m = meta.loc[ids]
        bands = pd.cut(m["age"], [0, 40, 60, 75, 200], labels=["<40", "40-59", "60-74", "75+"], right=False)
        for name_g, mask in [("female", m["sex"].eq(1)), ("male", m["sex"].eq(0))] + [
            (f"age {b}", bands.eq(b)) for b in bands.cat.categories
        ]:
            mask = mask.to_numpy()
            if mask.sum() >= 50:
                sub[name_g] = {"n": int(mask.sum()), "macro_auc": metrics.macro_auc(ty[mask], p_test[mask]),
                               "ci95": metrics.bootstrap_ci(metrics.macro_auc, ty[mask], p_test[mask], n=300),
                               "label_ece": label_ece(ty[mask], p_test[mask])}

        plots.roc_grid(ty, p_test, classes, fig_dir)
        plots.reliability(ty, sigmoid(tz), fig_dir, "reliability_uncalibrated", label="(no calibration)")
        plots.reliability(ty, p_test, fig_dir, "reliability_calibrated", label=f"({chosen})")
        top = sorted([(c, a) for c, a in per_label.items() if a is not None], key=lambda r: -ty[:, classes.index(r[0])].sum())[:20]
        rows = []
        for c, a in top:
            j = classes.index(c)
            b = metrics.bootstrap_ci(lambda yy, pp: metrics.binary_report(yy, pp)["auc"], ty[:, j], p_test[:, j], n=300)
            rows.append((f"{c} (n={int(ty[:, j].sum())})", a, b["low"], b["high"]))
        plots.forest(rows, fig_dir, "per_label_auc")
        plots.forest([(k, v["macro_auc"], v["ci95"]["low"], v["ci95"]["high"]) for k, v in sub.items()], fig_dir,
                     "subgroups_macro_auc", xlabel="macro AUC")

        scenarios = {}
        for key in z0.files:
            if key.startswith("test_logits_"):
                sc = key[len("test_logits_"):]
                pz = cal[chosen](np.mean([z[key] for _, z in members], axis=0))
                scenarios[sc] = {"test_macro_auc": metrics.macro_auc(ty, pz),
                                 "test_macro_auc_ci95": metrics.bootstrap_ci(metrics.macro_auc, ty, pz, n=300),
                                 "test_label_ece": label_ece(ty, pz)}
        report = {
            "task": task, "arch": arch, "seeds": len(members), "classes": classes,
            "missing_lead_scenarios": scenarios or None,
            "dataset": {"name": "PTB-XL", "split": "official folds: train 1-8, val 9, test 10",
                        "n_test": int(len(ty)), "n_val": int(len(vy))},
            "test_macro_auc": auc, "test_macro_auc_ci95": ci,
            "single_model_test_macro_auc": single,
            "calibration": {"chosen_on_validation": chosen, "validation_label_ece": val_scores, "params": params,
                            "test_label_ece_uncalibrated": label_ece(ty, sigmoid(tz)),
                            "test_label_ece": label_ece(ty, p_test),
                            "test_pooled_ece": metrics.ece(ty.ravel(), p_test.ravel()),
                            "test_brier": float(np.mean((p_test - ty) ** 2))},
            "per_label_auc": per_label, "subgroups": sub,
            "figures": sorted(str(p.relative_to(out)) for p in fig_dir.glob("*.png")),
        }
        results.write(out, name, report)
        reports.append(report)
        print(f"{name}: macro AUC {auc:.4f} ({ci['low']:.4f}-{ci['high']:.4f})  calibration {chosen}  "
              f"label ECE {report['calibration']['test_label_ece']:.4f}", flush=True)
    return reports
