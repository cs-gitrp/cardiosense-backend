"""Training, calibration and testing of the classical reader (rules: kaggle/job_classical_reader.py). Needs LightGBM; runs
on Kaggle, never on the server."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .. import conformal
from ..evidence import stats
from ..metrics import ece
from . import council, trees

CONFIGS = {"small": {"num_leaves": 7, "max_depth": 3}, "medium": {"num_leaves": 15, "max_depth": 5}}
PARAMS = {"objective": "binary", "learning_rate": 0.04, "min_data_in_leaf": 20, "feature_fraction": 0.3,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": 0, "deterministic": True,
          "force_row_wise": True, "verbose": -1}
MIN_TREES, MAX_TREES = 20, 600
MIN_TRAIN_POS, MIN_CAL_POS = 50, 10
ALPHA = (0.1, 0.005)  # the main model's: a wrong "unlikely", a wrong "likely"
CAL_AUC, TEST_AUC, TEST_MISSED, TEST_WRONG_LIKELY, TEST_MACRO = 0.80, 0.75, 0.20, 0.01, 0.80
PARITY = 1e-4


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(slope, offset) with Platt's smoothed targets, slope kept in [0.2, 5]."""
    from scipy.optimize import minimize

    y = np.asarray(y).astype(bool)
    t = np.where(y, (y.sum() + 1) / (y.sum() + 2), 1 / ((~y).sum() + 2))

    def loss(ab):
        z = ab[0] * raw + ab[1]
        s = 1 / (1 + np.exp(-np.clip(z, -35, 35)))
        g = s - t
        return float((np.logaddexp(0, z) - t * z).mean()), np.array([(g * raw).mean(), g.mean()])

    r = minimize(loss, [1.0, 0.0], jac=True, bounds=[(0.2, 5.0), (None, None)], method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def cross_validate(X: np.ndarray, Y: np.ndarray, group: np.ndarray, config: str, threads: int, max_trees: int = MAX_TREES) -> dict:
    """Per finding: the number of trees with the lowest mean log loss over the held-out groups, and the mean AUC there."""
    import lightgbm as lgb

    n_trees, aucs = [], []
    params = {**PARAMS, **CONFIGS[config], "num_threads": threads, "metric": ["binary_logloss", "auc"]}
    parts = [(group != g, group == g) for g in np.unique(group)]
    for j in range(Y.shape[1]):
        ll, au = [], []
        for tr, te in parts:
            if not 0 < Y[te, j].sum() < te.sum():
                continue
            d = lgb.Dataset(X[tr], Y[tr, j], params={"verbose": -1})
            ev: dict = {}
            lgb.train(params, d, max_trees, valid_sets=[lgb.Dataset(X[te], Y[te, j], reference=d)], valid_names=["v"],
                      callbacks=[lgb.record_evaluation(ev)])
            ll.append(ev["v"]["binary_logloss"])
            au.append(ev["v"]["auc"])
        k = max(min(MIN_TREES, max_trees), int(np.argmin(np.mean(ll, axis=0))) + 1)
        n_trees.append(k)
        aucs.append(float(np.mean([a[k - 1] for a in au])))
    return {"n_trees": n_trees, "auc": aucs, "mean_auc": float(np.mean(aucs))}


def fit_all(X: np.ndarray, Y: np.ndarray, config: str, n_trees: list[int], threads: int) -> list:
    import lightgbm as lgb

    params = {**PARAMS, **CONFIGS[config], "num_threads": threads}
    return [lgb.train(params, lgb.Dataset(X, Y[:, j], params={"verbose": -1}), n_trees[j]) for j in range(Y.shape[1])]


def raw_outputs(models: list, X: np.ndarray) -> np.ndarray:
    return np.stack([m.predict(X, raw_score=True) for m in models], axis=1)


def probabilities(raw: np.ndarray, ab: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(raw * ab[:, 0] + ab[:, 1])))


def choose_on_cal(codes, y_cal, p_cal) -> dict[str, str | None]:
    """Section 4, first half: None if the finding goes on to the test fold, else why it is not shown."""
    auc = stats.auc_columns(y_cal, p_cal)
    out = {}
    for j, c in enumerate(codes):
        n = int(y_cal[:, j].sum())
        if n < MIN_CAL_POS:
            out[c] = f"only {n} calibration cases"
        elif not auc[j] >= CAL_AUC:
            out[c] = f"too weak on the calibration fold (AUC {auc[j]:.2f})"
        else:
            out[c] = None
    return out


def confirm_on_test(codes, chosen: dict, y, p, calls) -> dict[str, str | None]:
    """Section 4, second half: the test fold can only remove a finding."""
    auc = stats.auc_columns(y, p)
    out = dict(chosen)
    for j, c in enumerate(codes):
        if chosen[c] is not None:
            continue
        yj = y[:, j].astype(bool)
        missed = float((calls[yj, j] == 0).mean()) if yj.sum() else 0.0
        wrong = float((calls[~yj, j] == 1).mean())
        if not auc[j] >= TEST_AUC:
            out[c] = f"too weak on the test fold (AUC {auc[j]:.2f})"
        elif yj.sum() >= 10 and missed > TEST_MISSED:
            out[c] = f"missed {100 * missed:.0f}% of the cases on the test fold"
        elif yj.sum() >= 10 and wrong > TEST_WRONG_LIKELY:
            out[c] = f"called it wrongly in {100 * wrong:.1f}% of ECGs without it on the test fold"
    return out


def auc_boots(y, ps: dict[str, np.ndarray], W: np.ndarray) -> dict[str, np.ndarray]:
    """{name: [resamples, findings]} AUCs on the same patient resamples (W: patient_weights)."""
    out = {k: np.empty((len(W), y.shape[1])) for k in ps}
    for b, w in enumerate(W.astype(int)):
        i = np.repeat(np.arange(len(w)), w)
        for k, p in ps.items():
            out[k][b] = stats.auc_columns(y[i], p[i])
    return out


def macro_table(auc: np.ndarray, boots: np.ndarray, cols: np.ndarray) -> dict:
    with stats._quiet():
        return {"macro_auc": round(float(np.nanmean(auc[cols])), 4), "ci95": council._ci(np.nanmean(boots[:, cols], axis=1)),
                "findings": int(np.isfinite(auc[cols]).sum())}


def export_bundle(out: Path, codes: list[str], names: dict, dumps: list[dict], ab: np.ndarray, fit: dict, facts: dict,
                  features: tuple[str, ...], required: list[str], typical: dict, parity_x: np.ndarray, parity_models: list) -> dict:
    """The served bundle: model.onnx, trees.npz (for the reasons), parity.npz (LightGBM's own numbers for the tests),
    bundle.json."""
    import onnx

    out.mkdir(parents=True, exist_ok=True)
    a = trees.flatten(dumps)
    onnx.save(trees.to_onnx(a, len(features), len(codes), ab), str(out / "model.onnx"))
    np.savez_compressed(out / "trees.npz", **a)
    contrib = np.stack([m.predict(parity_x, pred_contrib=True) for m in parity_models], axis=1)
    np.savez_compressed(out / "parity.npz", x=parity_x, raw=raw_outputs(parity_models, parity_x), contrib=contrib.astype(np.float32))
    files = {f: {"sha256": sha256(out / f), "bytes": (out / f).stat().st_size} for f in ("model.onnx", "trees.npz", "parity.npz")}
    bundle = {"name": "classical-reader", "version": "1", "created": time.strftime("%Y-%m-%d"), "files": files,
              "features": list(features), "required": required, "typical": typical,
              "findings": [{"code": c, "name": names.get(c, c), "platt": [float(ab[j, 0]), float(ab[j, 1])]}
                           for j, c in enumerate(codes)], "conformal": conformal.to_json(fit), **facts}
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1, allow_nan=False))
    return bundle
