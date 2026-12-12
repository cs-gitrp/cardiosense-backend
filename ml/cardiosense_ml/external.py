"""External validation: PTB-XL-trained 'all'-statement models on other countries' hospitals, no retraining.

For each external dataset and each mapped diagnosis with at least `min_pos` cases: AUC with a bootstrap CI,
calibration error after the PTB-XL-chosen calibration, and the same diagnosis on the PTB-XL test fold for the drop.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics, plots, results
from .data.challenge import PTBXL_TO_SNOMED, load_dataset
from .evaluate import sigmoid
from .infer import load_run, predict_logits


def run_external(run_dirs: list[Path], datasets: dict[str, Path], ptbxl_report: Path | None, out: str | Path,
                 min_pos: int = 25, n_boot: int = 500) -> dict:
    out = Path(out)
    models = [load_run(d) for d in run_dirs]
    classes = models[0][1]["classes"]
    mapped = [lab for lab in PTBXL_TO_SNOMED if lab in classes]
    cols = [classes.index(lab) for lab in mapped]
    temps = None
    ref_auc = {}
    if ptbxl_report and Path(ptbxl_report).exists():
        rep = json.loads(Path(ptbxl_report).read_text())
        ref_auc = rep.get("per_label_auc", {})
        cal = rep["calibration"]
        if cal["chosen_on_validation"] == "temperature":
            temps = np.full(len(classes), cal["params"]["temperature"])
        elif cal["chosen_on_validation"] == "temperature_per_label":
            temps = np.asarray(cal["params"]["temperature_per_label"])
    report = {"models": [str(d.name) for d in run_dirs], "labels": mapped, "datasets": {}}
    for name, root in datasets.items():
        x, y, info = load_dataset(root, name)
        z = np.mean([predict_logits(m, ck, x, dev) for m, ck, dev in models], axis=0)
        p = sigmoid(z / temps) if temps is not None else sigmoid(z)
        rows, per = [], {}
        for k, (lab, j) in enumerate(zip(mapped, cols)):
            pos = int(y[:, k].sum())
            if pos < min_pos or pos == len(y):
                continue
            auc = metrics.binary_report(y[:, k], p[:, j])["auc"]
            ci = metrics.bootstrap_ci(lambda a, b: metrics.binary_report(a, b)["auc"], y[:, k], p[:, j], n=n_boot)
            per[lab] = {"n_pos": pos, "auc": auc, "ci95": ci, "ece": metrics.ece(y[:, k], p[:, j]),
                        "ptbxl_test_auc": ref_auc.get(lab)}
            rows.append((f"{lab} (n={pos})", auc, ci["low"], ci["high"]))
        aucs = [v["auc"] for v in per.values()]
        report["datasets"][name] = {
            "n": int(len(y)), "macro_auc_mapped": float(np.mean(aucs)) if aucs else None,
            "labels": per, "median_seconds": float(np.median([i["seconds"] for i in info])),
        }
        if rows:
            plots.forest(rows, out / "figures" / "external", f"external_{name}", xlabel="AUC (no retraining)")
        print(f"{name}: n={len(y)}  macro AUC over {len(per)} mapped labels "
              f"{report['datasets'][name]['macro_auc_mapped']}", flush=True)
    results.write(out, "external_validation", report)
    return report
