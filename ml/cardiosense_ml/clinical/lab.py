"""Run the whole Clinical Risk Lab: evaluate, choose, refit, explain, save the model, write figures and model card.

  python -m cardiosense_ml.clinical --data <folder with processed.*.data> --out results/clinical --jobs 8

Writes results/clinical/clinical_lab.json (every number), loho_predictions.csv, figures/*.png|pdf,
clinical_model.joblib and model_card.md (generated from the JSON, so the card can't drift from the numbers).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed

from .. import results
from . import evaluate as ev
from . import report
from .data import BY_NAME, FEATURES, HOSPITALS, encoding_table, load
from .models import CONFIGS, make_model, used_features
from .predict import MODEL_FILE, SCHEMA_VERSION



def _log(t0, msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def _cv_one(y, hosp, r, n_boot):
    out = {}
    for m in ev.METHODS:
        P, B = r["prob"][m], r["pred"][m]
        out[m] = {"overall": ev.summarize(y, P, B, n_boot),
                  "by_hospital": {h: ev.summarize(y[hosp == h], P[hosp == h], B[hosp == h], n_boot)
                                  for h in HOSPITALS},
                  # like-for-like with leave-one-hospital-out: AUC within each hospital, then the mean of 4
                  "mean_auc_over_hospitals": ev.hospital_mean_ci(ev.fast_auc, y, P, hosp, n_boot)}
    return out


def _loho_one(y, hosp, r, n_boot):
    out = {}
    for m in ev.METHODS:
        p, b = r["prob"][m], r["pred"][m]
        out[m] = {
            "by_hospital": {h: {**ev.summarize(y[hosp == h], p[hosp == h], b[hosp == h], n_boot),
                                "threshold": r["thresholds"][h][m]} for h in HOSPITALS},
            "mean_auc": ev.hospital_mean_ci(ev.fast_auc, y, p, hosp, n_boot),
            "mean_brier": ev.hospital_mean_ci(ev.brier, y, p, hosp, n_boot),
            "pooled": ev.summarize(y, p, b, n_boot),
        }
    return out


def summarize_cv(y, hosp, cv_res, n_boot, n_jobs=1):
    outs = Parallel(n_jobs=n_jobs)(delayed(_cv_one)(y, hosp, r, n_boot) for r in cv_res.values())
    return dict(zip(cv_res, outs))


def summarize_loho(y, hosp, loho_res, n_boot, n_jobs=1):
    slim = [{k: r[k] for k in ("prob", "pred", "thresholds")} for r in loho_res.values()]
    outs = Parallel(n_jobs=n_jobs)(delayed(_loho_one)(y, hosp, r, n_boot) for r in slim)
    return dict(zip(loho_res, outs))


def fit_final(df: pd.DataFrame, choice: dict, seed=ev.SEED) -> dict:
    """Refit the chosen configuration on all rows and bundle what predict() needs."""
    X, y = df[FEATURES], df.y.to_numpy()
    fold = ev.fit_fold(choice["config"], X, y, seed)
    used = used_features(choice["config"])
    reference = {}
    for c in FEATURES:
        s = X[c].dropna()
        reference[c] = float(s.median()) if BY_NAME[c].kind == "numeric" else float(s.mode().iloc[0])
    return {
        "schema_version": SCHEMA_VERSION,
        "config": choice["config"],
        "calibration": choice["calibration"],
        "model": fold["models"][choice["calibration"]],
        "base": fold["models"]["none"],
        "threshold": fold["thresholds"][choice["calibration"]],
        "features_used": list(used),
        "reference": reference,
        "train_range": {c: [float(X[c].min()), float(X[c].max())] for c in FEATURES},
        "training_rows": int(len(df)),
        "training_disease_rate": float(y.mean()),
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run(data: str | Path, out: str | Path, repeats: int = 10, n_boot: int = 1000, n_jobs: int = 1,
        seed: int = ev.SEED, names: list[str] | None = None, figures: bool = True, perm_repeats: int = 30) -> dict:
    t0 = time.time()
    out = Path(out)
    names = list(names or CONFIGS)
    df, data_report = load(data)
    X, y, hosp = df[FEATURES], df.y.to_numpy(), df.hospital.to_numpy()
    _log(t0, f"data: {len(df)} rows, {len(data_report['exact_duplicates_dropped'])} duplicates dropped")

    cv_res = ev.run_cv(X, y, names, repeats=repeats, seed=seed, n_jobs=n_jobs)
    _log(t0, "protocol a (repeated CV) fitted")
    loho_res = ev.run_loho(X, y, hosp, names, seed=seed, n_jobs=n_jobs, keep_models=names)
    _log(t0, "protocol b (leave one hospital out) fitted")
    cv_sum = summarize_cv(y, hosp, cv_res, n_boot, n_jobs)
    loho_sum = summarize_loho(y, hosp, loho_res, n_boot, n_jobs)
    _log(t0, "summaries with bootstrap CIs done")
    shortcut = ev.shortcut_analysis(df, cv_res, loho_res, repeats=repeats, n_boot=n_boot, seed=seed)
    _log(t0, "protocol c (hospital shortcut) done")

    choice = ev.choose(loho_sum)
    final = fit_final(df, choice, seed)
    _log(t0, f"chosen: {choice['config']} + {choice['calibration']} calibration; refitted on all rows")

    explain = {"permutation_importance_loho": {}}
    for n in dict.fromkeys([choice["config"], "rf_flags"]):
        if n in loho_res:
            explain["permutation_importance_loho"][n] = ev.importance_loho(loho_res, n, X, y, hosp, seed,
                                                                            repeats=perm_repeats)
    shap_info, shap_ex = ev.shap_summary(final["base"], X)
    explain["shap_final_model"] = shap_info
    if CONFIGS[choice["config"]]["family"] == "points":
        explain["points_table"] = final["base"].table()
        if choice["calibration"] != "none":  # show what predict() will actually return for each total
            cal = final["model"].calibrated_classifiers_[0].calibrators[0]
            raw = np.array([r["probability"] for r in explain["points_table"]["risk"]])
            for r, q in zip(explain["points_table"]["risk"], cal.predict(raw)):
                r["shipped_probability"] = float(q)
        # the points table explains the shipped model; SHAP goes to the best-AUC model, refitted on all rows
        best = choice["best_by_auc"]
        shap_info, shap_ex = ev.shap_summary(make_model(best, seed).fit(X, y), X)
        explain["shap_best_auc_model"] = {"config": best, **shap_info}
    _log(t0, f"explanations done (SHAP: {shap_info['status']})")

    payload = {
        "dataset": "UCI Heart Disease, processed files of 4 hospitals (Janosi et al. 1988), CC BY 4.0",
        "target": "any angiographic disease (num > 0, i.e. > 50% narrowing in any major vessel)",
        "seed": seed,
        "protocols": {
            "cv": f"repeated stratified 5-fold CV, {repeats} repeats, all rows; metrics = mean over repeats of "
                  "metrics on pooled out-of-fold predictions",
            "loho": "train on 3 hospitals, test on the 4th; mean_* = mean of the 4 per-hospital values",
            "pooled_vs_within": "a pooled AUC over several hospitals also rewards telling the hospitals apart (their "
                                "disease rates differ from 36% to 93%); compare LOHO mean_auc with the CV "
                                "mean_auc_over_hospitals, which is measured the same way",
            "ci": f"95% percentile bootstrap over patients, {n_boot} resamples (test-sample uncertainty only)",
            "threshold": "Youden on inner 5-fold out-of-fold predictions within the training data",
            "calibration": "CalibratedClassifierCV(method, cv=inner 5-fold, ensemble=False) within the training data",
        },
        "data": data_report,
        "configs": CONFIGS,
        "cv": cv_sum,
        "loho": loho_sum,
        "shortcut": shortcut,
        "choice": choice,
        "final_model": {k: final[k] for k in ("config", "calibration", "threshold", "features_used",
                                              "training_rows", "training_disease_rate", "sklearn_version")},
        "explain": explain,
        "encoding_table": encoding_table(),
    }
    json_path = results.write(out, "clinical_lab", payload)
    final["code_commit"] = json.loads(json_path.read_text())["code_commit"]
    joblib.dump(final, out / MODEL_FILE, compress=3)
    cols = {"hospital": hosp, "y": y}
    for n in names:
        for m in ev.METHODS:
            cols[f"{n}__{m}"] = loho_res[n]["prob"][m]
    pd.DataFrame(cols).to_csv(out / "loho_predictions.csv", index=False, float_format="%.6f")
    _log(t0, f"wrote {json_path} and {out / MODEL_FILE}")

    record = json.loads(json_path.read_text())  # everything below reads numbers back from the results file
    if figures:
        record["figures"] = report.figures(record, y, hosp, loho_res, shap_ex, out / "figures")
        _log(t0, "figures written")
    (out / "model_card.md").write_text(report.model_card(record), encoding="utf-8")
    _log(t0, "model card written")
    return record
