"""Model zoo for the Clinical Risk Lab. Every model is one sklearn estimator taking the raw UCI frame (NaN = missing),
so imputation, scaling, one-hot encoding and missingness flags are fitted inside whatever data it is fitted on, and
cross-validation can never leak test rows into preprocessing.

Hyperparameters are fixed in advance (no tuning on any test data); they are sensible small-data defaults.

Configurations (name -> model family, features, missingness flags):
  lr/rf/hgb _flags : all 13 features + one 0/1 "was missing" flag per feature (the original CardioSense approach)
  lr/rf/hgb _all   : all 13 features, imputed, no flags
  lr/rf/hgb _core  : the 8 features recorded at all four hospitals (<= 30% missing in each), no flags
  points           : integer points on 6 binned core features, mapped to a probability (interpretable baseline)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .data import BINARY, CATEGORICAL, FEATURES, NUMERIC

# Recorded in every hospital (missing rate <= 30% in each; see data report). Left out: chol (100% missing in
# Switzerland), fbs (61% Switzerland), slope (65% Hungary, 51% VA), ca (>= 96% outside Cleveland), thal (83-90% in
# Hungary and VA).
CORE = ["age", "sex", "cp", "trestbps", "restecg", "thalach", "exang", "oldpeak"]
FEATURE_SETS = {"all": FEATURES, "core": CORE}

CONFIGS: dict[str, dict] = {
    "lr_flags": {"family": "lr", "features": "all", "flags": True},
    "lr_all": {"family": "lr", "features": "all", "flags": False},
    "lr_core": {"family": "lr", "features": "core", "flags": False},
    "rf_flags": {"family": "rf", "features": "all", "flags": True},
    "rf_all": {"family": "rf", "features": "all", "flags": False},
    "rf_core": {"family": "rf", "features": "core", "flags": False},
    "hgb_flags": {"family": "hgb", "features": "all", "flags": True},
    "hgb_all": {"family": "hgb", "features": "all", "flags": False},
    "hgb_core": {"family": "hgb", "features": "core", "flags": False},
    "points": {"family": "points", "features": "core", "flags": False},
}
FAMILY_NAMES = {"lr": "Logistic regression", "rf": "Random forest", "hgb": "Gradient boosting (HistGB)",
                "points": "Points score"}
# simplest first: used to break near-ties when choosing the model to ship
SIMPLICITY = ["points", "lr_core", "lr_all", "rf_core", "rf_all", "hgb_core", "hgb_all",
              "lr_flags", "rf_flags", "hgb_flags"]


def preprocessor(features: list[str], scale: bool, flags: bool) -> ColumnTransformer:
    num = [c for c in NUMERIC if c in features]
    cat = [c for c in CATEGORICAL if c in features]
    binary = [c for c in BINARY if c in features]
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    parts = [
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
    ]
    if flags:
        parts.append(("flags", MissingIndicator(features="all"), list(features)))
    return ColumnTransformer([p for p in parts if p[2]], remainder="drop", verbose_feature_names_out=False)


def make_model(name: str, seed: int = 0):
    cfg = CONFIGS[name]
    feats = FEATURE_SETS[cfg["features"]]
    fam = cfg["family"]
    if fam == "points":
        return PointsScore()
    if fam == "lr":
        clf = LogisticRegression(C=1.0, max_iter=5000)
    elif fam == "rf":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", random_state=seed,
                                     n_jobs=1)
    elif fam == "hgb":
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=20,
                                             l2_regularization=1.0, early_stopping=False, random_state=seed)
    else:
        raise KeyError(fam)
    return Pipeline([("prep", preprocessor(feats, scale=fam == "lr", flags=cfg["flags"])), ("clf", clf)])


# ---------------------------------------------------------------- points score

# (feature, label, test) on the frame after filling missing values with the training median / most common value
POINT_BINS = [
    ("age", "age 45-54", lambda s: (s >= 45) & (s < 55)),
    ("age", "age 55-64", lambda s: (s >= 55) & (s < 65)),
    ("age", "age 65+", lambda s: s >= 65),
    ("sex", "male", lambda s: s == 1),
    ("cp", "referred without chest pain (asymptomatic)", lambda s: s == 4),
    ("exang", "angina on exercise", lambda s: s == 1),
    ("oldpeak", "ST depression 1-1.9 mm", lambda s: (s >= 1) & (s < 2)),
    ("oldpeak", "ST depression 2+ mm", lambda s: s >= 2),
    ("thalach", "max heart rate 120-149", lambda s: (s >= 120) & (s < 150)),
    ("thalach", "max heart rate < 120", lambda s: s < 120),
]


POINT_FEATURES = list(dict.fromkeys(c for c, _, _ in POINT_BINS))


def point_indicators(X: pd.DataFrame) -> np.ndarray:
    return np.column_stack([fn(X[col]).fillna(False).to_numpy(bool) for col, _, fn in POINT_BINS]).astype(float)


def used_features(name: str) -> list[str]:
    cfg = CONFIGS[name]
    return list(POINT_FEATURES) if cfg["family"] == "points" else list(FEATURE_SETS[cfg["features"]])


class PointsScore(ClassifierMixin, BaseEstimator):
    """Integer points per bin (bins fixed in advance by clinical convention, so nothing about the bins is learned).

    fit: missing values are filled with the training median (numbers) or most common value (codes), learned in fit
    like any imputer; logistic regression on the 0/1 bin indicators; points = coefficient / (largest |coefficient| / max_points),
    rounded; then a one-variable logistic regression maps the total points to a probability. Evaluated as the
    rounded score, i.e. exactly what a person adding points on paper would get.
    """

    def __init__(self, max_points: int = 5, C: float = 1.0):
        self.max_points = max_points
        self.C = C

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        self.fill_ = {c: float(X[c].median()) if c in NUMERIC else float(X[c].mode().iloc[0])
                      for c in POINT_FEATURES}
        Z = point_indicators(self._filled(X))
        lr = LogisticRegression(C=self.C, max_iter=5000).fit(Z, y)
        coef = lr.coef_.ravel()
        unit = np.abs(coef).max() / self.max_points or 1.0
        self.points_ = np.round(coef / unit).astype(int)
        self.map_ = LogisticRegression(C=1e6, max_iter=5000).fit(self.total(X)[:, None], y)
        self.classes_ = self.map_.classes_
        return self

    def _filled(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[POINT_FEATURES].astype(float).fillna(self.fill_)

    def total(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "fill_")
        return point_indicators(self._filled(X)) @ self.points_

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "points_")
        return self.map_.predict_proba(self.total(X)[:, None].astype(float))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    def table(self) -> dict:
        """Points per bin, and the probability for every reachable total."""
        check_is_fitted(self, "points_")
        by_feat = {}
        for (c, _, _), p in zip(POINT_BINS, self.points_):
            by_feat.setdefault(c, [0]).append(int(p))  # 0 = in none of this feature's bins
        lo, hi = sum(min(v) for v in by_feat.values()), sum(max(v) for v in by_feat.values())
        grid = np.arange(lo, hi + 1, dtype=float)[:, None]
        return {"points": [{"bin": lab, "points": int(p)} for (_, lab, _), p in zip(POINT_BINS, self.points_)],
                "risk": [{"total": int(t), "probability": float(p)}
                         for t, p in zip(grid.ravel(), self.map_.predict_proba(grid)[:, 1])]}
