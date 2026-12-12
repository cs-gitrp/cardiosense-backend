"""What the web page calls: predict(form) -> probability, calibration, top factors, warnings.

  from cardiosense_ml.clinical.predict import predict
  predict({"age": 58, "sex": "male", "chest_pain": "asymptomatic", "resting_bp": 140, "max_heart_rate": 125,
           "exercise_angina": "yes", "st_depression": 1.8})

Bad input raises data.InputError listing every problem (unknown field, out-of-range number, unknown label or code,
missing required field). The model file is our own (results/clinical/clinical_model.joblib); joblib files run code
when loaded, so never point this at a file from anywhere else.
"""
from __future__ import annotations

import warnings as _warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import BY_NAME, FEATURES, encode_form
from .models import CORE, POINT_BINS, PointsScore
MODEL_FILE = "clinical_model.joblib"
SCHEMA_VERSION = 1
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "results" / "clinical" / MODEL_FILE
NOTICE = ("Education and research demo, not a medical device: do not use it to make decisions about anyone's health. "
          "Trained on {n} patients referred for angiography at four hospitals in the 1980s: it estimates the chance "
          "of coronary disease on angiography for people who were referred for one, not the risk of a person "
          "without symptoms, and it is not a screening tool.")
ASYMPTOMATIC = ("'Asymptomatic' here means referred for angiography without chest pain, for another reason such as "
                "an abnormal test; such patients often had disease. It does not mean that having no chest pain "
                "raises anyone's risk.")
EPS = 1e-6


@lru_cache(maxsize=4)
def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"{path}: model schema {bundle.get('schema_version')} != expected {SCHEMA_VERSION}")
    if bundle.get("sklearn_version") != sklearn.__version__:
        _warnings.warn(f"model saved with scikit-learn {bundle.get('sklearn_version')}, running "
                       f"{sklearn.__version__}: refit or pin the version", RuntimeWarning, stacklevel=2)
    return bundle


def _show(name: str, v: float) -> str:
    f = BY_NAME[name]
    if f.codes:
        return f.codes[int(v)]
    return f"{v:g} {f.unit}".strip() if f.unit != "count" else f"{v:g}"


def _logodds(est, X: pd.DataFrame) -> np.ndarray:
    p = np.clip(est.predict_proba(X)[:, 1], EPS, 1 - EPS)
    return np.log(p / (1 - p))


def predict(form: Mapping[str, Any], model: dict | str | Path | None = None, top_k: int = 5,
            uci_codes: bool = False) -> dict:
    """uci_codes=True: multi-level fields may be given as original UCI codes (cp 1-4, thal 3/6/7, ...)."""
    bundle = model if isinstance(model, dict) else load_model(model or DEFAULT_MODEL)
    row = encode_form(form, uci_codes=uci_codes)  # raises InputError
    used = bundle["features_used"]
    X = pd.DataFrame([row], columns=FEATURES)
    p = float(bundle["model"].predict_proba(X)[0, 1])
    p_raw = float(bundle["base"].predict_proba(X)[0, 1])

    given = [c for c in used if not np.isnan(row[c])]
    factors = []
    if isinstance(bundle["base"], PointsScore):
        # the points themselves: exact, and what a person checking the table would see
        score = bundle["base"]
        Xf = score._filled(X)
        slope = float(score.map_.coef_[0, 0])
        for (c, lab, fn), pts in zip(POINT_BINS, score.points_):
            if pts and c in given and bool(fn(Xf[c]).iloc[0]):
                factors.append({"field": BY_NAME[c].alias, "label": lab, "value": _show(c, row[c]), "points": int(pts),
                                "effect": "raises risk" if pts > 0 else "lowers risk", "log_odds": slope * int(pts)})
        factors.sort(key=lambda f: -abs(f["log_odds"]))
        given = []
    # other models: change in the (uncalibrated) log-odds when this value is replaced by the typical training value
    if given:
        base_lo = _logodds(bundle["base"], X)[0]
        Xr = pd.concat([X] * len(given), ignore_index=True)
        for i, c in enumerate(given):
            Xr.loc[i, c] = bundle["reference"][c]
        deltas = base_lo - _logodds(bundle["base"], Xr)
        for c, dlt in zip(given, deltas):
            if abs(dlt) >= 0.01:
                factors.append({"field": BY_NAME[c].alias, "label": BY_NAME[c].label, "value": _show(c, row[c]),
                                "typical": _show(c, bundle["reference"][c]),
                                "effect": "raises risk" if dlt > 0 else "lowers risk", "log_odds": float(dlt)})
        factors.sort(key=lambda f: -abs(f["log_odds"]))

    warns = []
    for c in used:
        f = BY_NAME[c]
        if np.isnan(row[c]):
            warns.append(f"{f.label} not given: treated as the typical value ({_show(c, bundle['reference'][c])}).")
        else:
            lo, hi = bundle["train_range"][c]
            if not lo <= row[c] <= hi:
                warns.append(f"{f.label} {_show(c, row[c])} is outside the range seen in training "
                             f"({lo:g}-{hi:g}): the estimate is an extrapolation.")
    ignored = [c for c in FEATURES if c not in used and not np.isnan(row[c])]
    rare = [BY_NAME[c].alias for c in ignored if c not in CORE]
    other = [BY_NAME[c].alias for c in ignored if c in CORE]
    if rare:
        warns.append(f"Not used: {', '.join(rare)} (recorded at too few of the four hospitals to learn from).")
    if other:
        warns.append(f"Not used: {', '.join(other)} (not part of this model).")
    if p < 0.01 or p > 0.99:
        warns.append("The model is at the edge of its range here: read it as below 1% or above 99%, not exact.")
    if "cp" in used and row["cp"] == 4:
        warns.append(ASYMPTOMATIC)
    missing = sum(np.isnan(row[c]) for c in used)
    if missing * 2 >= len(used):
        warns.append(f"{missing} of the {len(used)} inputs this model uses are missing: treat the result as very rough.")
    warns.append(NOTICE.format(n=bundle["training_rows"]))
    return {
        "probability": p,
        "calibrated": {"applied": bundle["calibration"] != "none", "method": bundle["calibration"],
                       "uncalibrated_probability": p_raw},
        "top_factors": factors[:top_k],
        "warnings": warns,
        "model": {"config": bundle["config"], "trained_rows": bundle["training_rows"],
                  "code_commit": bundle.get("code_commit")},
    }
