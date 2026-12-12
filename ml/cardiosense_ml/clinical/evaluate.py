"""Clinical Risk Lab evaluation: three protocols, calibration, the hospital-shortcut analysis, explanations.

  a. cv       repeated stratified 5-fold CV (10 repeats) on all rows (the protocol the original model was judged by)
  b. loho     leave-one-hospital-out: train on three hospitals, test on the fourth, for each hospital
  c. shortcut how well hospital identity alone and the missingness flags alone predict disease; how much the main
              models lose without the flags; which features act as hospital proxies

Inside every training set (never touching the test rows): preprocessing is fitted, inner 5-fold out-of-fold
predictions give the Youden threshold, and CalibratedClassifierCV (sigmoid and isotonic, ensemble=False) is fitted
on the same inner folds. Every metric carries a 95% percentile bootstrap interval over patients (1,000 resamples):
it reflects test-sample uncertainty, not retraining variability (for CV the spread over repeats is reported too).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .. import metrics
from .data import FEATURES, HOSPITALS
from .models import CONFIGS, SIMPLICITY, make_model

SEED = 42
INNER_FOLDS = 5
METHODS = ("none", "sigmoid", "isotonic")
EPS = 1e-6


# ---------------------------------------------------------------- fitting inside one training set

def youden(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 (predict disease when p >= threshold)."""
    fpr, tpr, thr = roc_curve(y, p)
    j = int(np.argmax(tpr - fpr))
    return float(min(thr[j], 1.0))


def _response(est) -> str:
    # the same choice CalibratedClassifierCV makes, so our inner OOF scores are exactly what its calibrator saw
    return "decision_function" if hasattr(est, "decision_function") else "predict_proba"


def _score(est, X, method: str) -> np.ndarray:
    out = getattr(est, method)(X)
    return out[:, 1] if out.ndim == 2 else out


def fit_fold(name: str, X: pd.DataFrame, y: np.ndarray, seed: int = SEED) -> dict:
    """Fit one configuration on training data only: uncalibrated + sigmoid + isotonic, each with its Youden threshold.

    Thresholds come from inner 5-fold out-of-fold predictions (in-sample random-forest scores are near 0/1 and would
    give a useless threshold); calibrated thresholds map those same OOF scores through the fitted calibrator.
    """
    y = np.asarray(y)
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    base = make_model(name, seed)
    method = _response(base)
    oof = cross_val_predict(clone(base), X, y, cv=inner, method=method)
    oof = oof[:, 1] if oof.ndim == 2 else oof
    models, thresholds = {}, {}
    thresholds["none"] = youden(y, expit(oof) if method == "decision_function" else oof)
    for m in ("sigmoid", "isotonic"):
        ccv = CalibratedClassifierCV(clone(base), method=m, cv=inner, ensemble=False).fit(X, y)
        cal = ccv.calibrated_classifiers_[0]
        thresholds[m] = youden(y, cal.calibrators[0].predict(oof))
        models[m] = ccv
        models["none"] = cal.estimator  # base refit on all training rows (identical in both)
    return {"name": name, "models": models, "thresholds": thresholds, "response": method}


def predict_fold(fold: dict, X: pd.DataFrame) -> dict[str, np.ndarray]:
    return {m: fold["models"][m].predict_proba(X)[:, 1] for m in METHODS}


def _fit_predict(name, X, y, train, test, seed):
    fold = fit_fold(name, X.iloc[train], y[train], seed)
    p = predict_fold(fold, X.iloc[test])
    return p, fold["thresholds"]


# ---------------------------------------------------------------- protocols

def cv_splits(y: np.ndarray, repeats: int = 10, folds: int = 5, seed: int = SEED):
    return [(r, tr, te) for r in range(repeats)
            for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(np.zeros(len(y)), y)]


def loho_splits(hospital: np.ndarray):
    return [(h, np.flatnonzero(hospital != h), np.flatnonzero(hospital == h)) for h in HOSPITALS]


def run_cv(X, y, names, repeats=10, folds=5, seed=SEED, n_jobs=1) -> dict:
    """-> {name: {"prob": {method: (n, repeats)}, "pred": {method: (n, repeats) 0/1}}}"""
    splits = cv_splits(y, repeats, folds, seed)
    tasks = [(n, r, tr, te) for n in names for r, tr, te in splits]
    outs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(n, X, y, tr, te, seed + r) for n, r, tr, te in tasks)
    res = {n: {"prob": {m: np.full((len(y), repeats), np.nan) for m in METHODS},
               "pred": {m: np.full((len(y), repeats), np.nan) for m in METHODS}} for n in names}
    for (n, r, _, te), (p, thr) in zip(tasks, outs):
        for m in METHODS:
            res[n]["prob"][m][te, r] = p[m]
            res[n]["pred"][m][te, r] = p[m] >= thr[m]
    return res


def run_loho(X, y, hospital, names, seed=SEED, n_jobs=1, keep_models=()) -> dict:
    """-> {name: {"prob": {method: (n,)}, "pred": ..., "thresholds": {hospital: {method: t}}, "models": {...}}}"""
    splits = loho_splits(hospital)
    tasks = [(n, h, tr, te) for n in names for h, tr, te in splits]
    folds = Parallel(n_jobs=n_jobs)(delayed(fit_fold)(n, X.iloc[tr], y[tr], seed) for n, _, tr, _ in tasks)
    res = {n: {"prob": {m: np.full(len(y), np.nan) for m in METHODS},
               "pred": {m: np.full(len(y), np.nan) for m in METHODS}, "thresholds": {}, "models": {}}
           for n in names}
    for (n, h, _, te), fold in zip(tasks, folds):
        p = predict_fold(fold, X.iloc[te])
        for m in METHODS:
            res[n]["prob"][m][te] = p[m]
            res[n]["pred"][m][te] = p[m] >= fold["thresholds"][m]
        res[n]["thresholds"][h] = fold["thresholds"]
        if n in keep_models:
            res[n]["models"][h] = fold
    return res


# ---------------------------------------------------------------- metrics (vectorised over CV repeats)

def _cols(p):
    p = np.asarray(p, float)
    return p[:, None] if p.ndim == 1 else p


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC (ties count half); for (n, R) predictions the mean over the R columns."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC needs both classes")
    r = rankdata(_cols(p), axis=0)
    return float(np.mean((r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)))


def brier(y, p) -> float:
    return float(np.mean((_cols(p) - np.asarray(y, float)[:, None]) ** 2))


_EDGES = np.linspace(0, 1, 11)


def ece(y, p) -> float:
    """Equal-width 10-bin ECE, identical to metrics.ece; mean over columns."""
    y, P = np.asarray(y, float), _cols(p)
    vals = []
    for p_ in P.T:
        b = np.digitize(p_, _EDGES[1:-1])
        sp, sy = np.bincount(b, p_, 10), np.bincount(b, y, 10)
        vals.append(float(np.abs(sy - sp).sum() / len(y)))
    return float(np.mean(vals))


def sensitivity(y, pred) -> float:
    y = np.asarray(y).astype(bool)
    if not y.any():
        raise ValueError("no positives")
    return float(_cols(pred)[y].mean())


def specificity(y, pred) -> float:
    y = np.asarray(y).astype(bool)
    if y.all():
        raise ValueError("no negatives")
    return float(1 - _cols(pred)[~y].mean())


def citl(y, p) -> float:
    """Calibration-in-the-large: intercept a in logit P(y) = a + logit(p) (0 = right on average, > 0 = under-predicts)."""
    y = np.asarray(y, float)
    if y.min() == y.max():
        raise ValueError("calibration-in-the-large needs both classes")
    o = logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))
    score = lambda a: float((y - expit(a + o)).sum())  # noqa: E731  (decreasing in a; root = the MLE)
    lo, hi = -30.0, 30.0
    return float(brentq(score, lo, hi, xtol=1e-10))


def calibration_slope(y, p) -> float:
    o = logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))[:, None]
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(o, y).coef_[0, 0])


METRICS: dict[str, tuple[Callable, str]] = {  # name -> (fn, which input: prob or pred)
    "auc": (fast_auc, "prob"), "brier": (brier, "prob"), "ece": (ece, "prob"),
    "sensitivity": (sensitivity, "pred"), "specificity": (specificity, "pred"),
}


def _ci(fn, y, p, n_boot):
    if n_boot <= 0:
        return {}
    ci = metrics.bootstrap_ci(fn, y, p, n=n_boot, seed=SEED)
    return {"low": ci["low"], "high": ci["high"]}


def summarize(y, prob, pred, n_boot=1000, calib=True) -> dict:
    """Metrics with 95% bootstrap CIs. prob/pred: (n,) or (n, repeats)."""
    y = np.asarray(y)
    out = {"n": int(len(y)), "n_disease": int(y.sum())}
    for k, (fn, src) in METRICS.items():
        x = prob if src == "prob" else pred
        try:
            out[k] = {"value": fn(y, x), **_ci(fn, y, x, n_boot)}
        except ValueError:
            out[k] = None
    P = _cols(prob)
    if P.shape[1] > 1 and out["auc"] is not None:
        per = [fast_auc(y, P[:, r]) for r in range(P.shape[1])]
        out["auc"]["repeat_min"], out["auc"]["repeat_max"] = float(min(per)), float(max(per))
    out["mean_predicted"] = float(P.mean())
    out["observed_rate"] = float(y.mean())
    if calib and P.shape[1] == 1 and 0 < y.sum() < len(y):
        out["citl"] = {"value": citl(y, P[:, 0]), **_ci(citl, y, P[:, 0], n_boot)}
        out["calibration_slope"] = calibration_slope(y, P[:, 0])
    return out


def hospital_mean_ci(fn, y, p, groups, n_boot=1000, seed=SEED) -> dict:
    """Mean over hospitals of a per-hospital metric; CI from resampling patients within each hospital."""
    y, p = np.asarray(y), np.asarray(p)
    idx = {h: np.flatnonzero(groups == h) for h in HOSPITALS}
    value = float(np.mean([fn(y[i], p[i]) for i in idx.values()]))
    rng = np.random.RandomState(seed)
    stats = []
    for _ in range(n_boot):
        try:
            stats.append(np.mean([fn(y[i], p[i]) for i in (rng.choice(v, len(v)) for v in idx.values())]))
        except ValueError:
            continue
    if not stats:
        return {"value": value}
    return {"value": value, "low": float(np.percentile(stats, 2.5)), "high": float(np.percentile(stats, 97.5))}


def paired_delta(y, pa, pb, fn=fast_auc, n_boot=1000) -> dict:
    """fn(a) - fn(b) on the same patients, CI from paired resampling."""
    A, B = _cols(pa), _cols(pb)
    k = A.shape[1]
    s = np.hstack([A, B])
    f = lambda yy, ss: fn(yy, ss[:, :k]) - fn(yy, ss[:, k:])  # noqa: E731
    return {"value": f(np.asarray(y), s), **_ci(f, np.asarray(y), s, n_boot)}


# ---------------------------------------------------------------- shortcut models

def hospital_only_model():
    return Pipeline([("prep", ColumnTransformer([("h", OneHotEncoder(handle_unknown="ignore"), ["hospital"])])),
                     ("clf", LogisticRegression(max_iter=5000))])


def flags_only_model():
    return Pipeline([("prep", ColumnTransformer([("f", MissingIndicator(features="all"), FEATURES)])),
                     ("clf", LogisticRegression(max_iter=5000))])


def _oof_simple(factory, X, y, splits, n, repeats):
    P = np.full((n, repeats), np.nan)
    for r, tr, te in splits:
        P[te, r] = factory().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return P


def shortcut_analysis(df: pd.DataFrame, cv_res: dict, loho_res: dict, repeats=10, n_boot=1000, seed=SEED) -> dict:
    y, hosp = df.y.to_numpy(), df.hospital.to_numpy()
    X = df[FEATURES + ["hospital"]]
    splits = cv_splits(y, repeats, 5, seed)
    out = {}
    P_h = _oof_simple(hospital_only_model, X, y, splits, len(y), repeats)
    out["hospital_only_cv"] = {"auc": {"value": fast_auc(y, P_h), **_ci(fast_auc, y, P_h, n_boot)}}
    P_f = _oof_simple(flags_only_model, X, y, splits, len(y), repeats)
    out["flags_only_cv"] = {"auc": {"value": fast_auc(y, P_f), **_ci(fast_auc, y, P_f, n_boot)}}
    p_f = np.full(len(y), np.nan)
    for h, tr, te in loho_splits(hosp):
        p_f[te] = flags_only_model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    out["flags_only_loho"] = {
        "by_hospital": {h: {"value": fast_auc(y[hosp == h], p_f[hosp == h]),
                            **_ci(fast_auc, y[hosp == h], p_f[hosp == h], n_boot)} for h in HOSPITALS},
        "mean_auc": hospital_mean_ci(fast_auc, y, p_f, hosp, n_boot)}
    # flags -> hospital: how completely the missingness pattern identifies the source hospital
    Xf = MissingIndicator(features="all").fit_transform(df[FEATURES]).astype(float)
    ph = cross_val_predict(LogisticRegression(max_iter=5000), Xf, hosp,
                           cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    acc = lambda a, b: float(accuracy_score(a, b))  # noqa: E731
    out["flags_identify_hospital"] = {
        "accuracy": {"value": acc(hosp, ph), **_ci(acc, hosp, ph, n_boot)},
        "balanced_accuracy": float(balanced_accuracy_score(hosp, ph)),
        "chance_accuracy": float(pd.Series(hosp).value_counts(normalize=True).max()),
        "confusion": pd.crosstab(pd.Series(hosp, name="true"), pd.Series(ph, name="predicted"))
                       .reindex(index=HOSPITALS, columns=HOSPITALS, fill_value=0).astype(int).to_dict("index"),
    }
    # each model family with vs without the flags (positive = the flags add AUC)
    out["flags_vs_no_flags"] = {}
    for fam in ("lr", "rf", "hgb"):
        a, b = f"{fam}_flags", f"{fam}_all"
        if a not in cv_res or b not in cv_res:
            continue
        row = {"cv": paired_delta(y, cv_res[a]["prob"]["none"], cv_res[b]["prob"]["none"], n_boot=n_boot),
               "loho_by_hospital": {}}
        for h in HOSPITALS:
            m = hosp == h
            row["loho_by_hospital"][h] = paired_delta(y[m], loho_res[a]["prob"]["none"][m],
                                                      loho_res[b]["prob"]["none"][m], n_boot=n_boot)
        row["loho_mean"] = float(np.mean([v["value"] for v in row["loho_by_hospital"].values()]))
        out["flags_vs_no_flags"][fam] = row
    out["hospital_proxies"] = hospital_proxies(df, seed)
    return out


def hospital_proxies(df: pd.DataFrame, seed=SEED) -> dict:
    """Per feature: missing rate by hospital, and how well that one feature (value + missing flag) names the hospital
    (5-fold balanced accuracy of a depth-3 tree; chance 0.25). Proxy = missing-rate spread >= 0.5 or accuracy >= 0.5."""
    hosp = df.hospital.to_numpy()
    out = {}
    for c in FEATURES:
        model = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                          ("tree", DecisionTreeClassifier(max_depth=3, random_state=seed))])
        pred = cross_val_predict(model, df[[c]], hosp, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
        miss = {h: float(df.loc[df.hospital == h, c].isna().mean()) for h in HOSPITALS}
        spread = max(miss.values()) - min(miss.values())
        bacc = float(balanced_accuracy_score(hosp, pred))
        out[c] = {"missing_rate": miss, "missing_spread": spread, "hospital_balanced_accuracy": bacc,
                  "proxy": bool(spread >= 0.5 or bacc >= 0.5)}
    return out


# ---------------------------------------------------------------- choosing the model to ship

def choose(loho_summary: dict, tolerance: float = 0.01) -> dict:
    """Rule fixed before looking at results:
    1. no *_flags model: on the web form 'missing' means 'the person didn't type it', not 'this hospital didn't
       record it', so the flags would carry the wrong meaning (and they mostly encode the hospital);
    2. rank by mean per-hospital leave-one-hospital-out AUC (uncalibrated);
    3. among those within `tolerance` of the best, take the simplest (SIMPLICITY order);
    4. calibration: the method with the lowest mean per-hospital LOHO Brier score.
    """
    cands = {n: s for n, s in loho_summary.items() if not CONFIGS[n]["flags"]}
    auc = {n: s["none"]["mean_auc"]["value"] for n, s in cands.items()}
    best = max(auc.values())
    near = [n for n in SIMPLICITY if n in auc and auc[n] >= best - tolerance]
    chosen = near[0]
    briers = {m: cands[chosen][m]["mean_brier"]["value"] for m in METHODS}
    method = min(briers, key=briers.get)
    return {"config": chosen, "calibration": method, "rule": choose.__doc__.strip(), "tolerance": tolerance,
            "best_mean_loho_auc": best, "best_by_auc": max(auc, key=auc.get), "within_tolerance": near,
            "mean_loho_auc": auc, "mean_loho_brier_by_method": briers}


# ---------------------------------------------------------------- explanations

def importance_loho(loho_res: dict, name: str, X: pd.DataFrame, y, hospital, seed=SEED, repeats=30) -> dict:
    """Permutation importance (drop in AUC) of the uncalibrated model on each held-out hospital."""
    out = {}
    for h in HOSPITALS:
        m = hospital == h
        est = loho_res[name]["models"][h]["models"]["none"]
        r = permutation_importance(est, X[m], y[m], scoring="roc_auc", n_repeats=repeats, random_state=seed,
                                   n_jobs=1)
        out[h] = {c: {"mean": float(r.importances_mean[i]), "sd": float(r.importances_std[i])}
                  for i, c in enumerate(X.columns)}
    out["mean_over_hospitals"] = {c: float(np.mean([out[h][c]["mean"] for h in HOSPITALS])) for c in X.columns}
    return out


def shap_summary(base, X: pd.DataFrame) -> tuple[dict, object]:
    """Mean |SHAP| per original feature for the fitted (uncalibrated) pipeline, on log-odds. -> (summary, explanation)."""
    try:
        import shap
    except Exception as e:  # pragma: no cover - depends on the environment
        return {"status": f"skipped: shap not importable ({type(e).__name__})"}, None
    if not hasattr(base, "named_steps"):
        return {"status": "skipped: points score (its points table is the explanation)"}, None
    prep, clf = base.named_steps["prep"], base.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index).astype(float)
    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, Xt)
    else:
        explainer = shap.TreeExplainer(clf)
    ex = explainer(Xt)
    vals = ex.values
    if vals.ndim == 3:  # random forest: one slice per class
        vals = vals[:, :, 1]
        ex = ex[:, :, 1]
    owner = {}
    for j, col in enumerate(Xt.columns):
        owner.setdefault(next((f for f in FEATURES if col == f or col.startswith(f + "_")), col), []).append(j)
    per = {f: float(np.abs(vals[:, js].sum(1)).mean()) for f, js in owner.items()}
    return {"status": "ok", "shap_version": shap.__version__, "explainer": type(explainer).__name__,
            "scale": "probability" if type(clf).__name__ == "RandomForestClassifier" else "log-odds",
            "mean_abs_by_feature": dict(sorted(per.items(), key=lambda kv: -kv[1]))}, ex
