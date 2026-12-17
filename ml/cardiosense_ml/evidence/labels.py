"""PTB-XL labels and record facts for the evidence files: the 71 served statements, age bands, sex, label certainty.

Everything here reads only the two PTB-XL metadata files (ptbxl_database.csv, scp_statements.csv), so it runs the
same on Kaggle and on the PC.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

AGE_BANDS = (("<40", 0, 40), ("40-59", 40, 60), ("60-74", 60, 75), ("75+", 75, 10_000))
SEX = {0: "male", 1: "female"}  # PTB-XL: 0 male, 1 female
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
PTBXL_OLD_AGE = 300  # PTB-XL stores ages above 89 as 300 (privacy)
NOISE_COLUMNS = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")


def load_meta(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    if not (root / "ptbxl_database.csv").exists():
        hits = sorted(root.rglob("ptbxl_database.csv"))
        if not hits:
            raise FileNotFoundError(f"ptbxl_database.csv not found under {root}")
        root = hits[0].parent
    meta = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    return meta, scp


def age_band(age) -> str | None:
    """PTB-XL age -> band; 300 (over 89) is 75+; missing -> None."""
    if age is None or not np.isfinite(age):
        return None
    for name, lo, hi in AGE_BANDS:
        if lo <= age < hi:
            return name
    return None


def sex_name(sex) -> str | None:
    try:
        return SEX.get(int(sex))
    except (TypeError, ValueError):
        return None


def multi_hot(meta: pd.DataFrame, codes: list[str]) -> np.ndarray:
    """[records, statements] int8: the "all" task of the PTB-XL benchmark (any likelihood counts, as in training)."""
    col = {c: j for j, c in enumerate(codes)}
    y = np.zeros((len(meta), len(codes)), np.int8)
    for i, sc in enumerate(meta["scp_codes"]):
        for c in sc:
            if c in col:
                y[i, col[c]] = 1
    return y


def likelihoods(meta: pd.DataFrame, codes: list[str]) -> np.ndarray:
    """[records, statements] float: the cardiologist's likelihood (0-100) where the statement is present, NaN where
    absent. Rhythm and form statements are mostly stored with likelihood 0 (= not graded), not "unlikely"."""
    col = {c: j for j, c in enumerate(codes)}
    out = np.full((len(meta), len(codes)), np.nan)
    for i, sc in enumerate(meta["scp_codes"]):
        for c, v in sc.items():
            if c in col:
                out[i, col[c]] = float(v)
    return out


def dominant(meta: pd.DataFrame, scp: pd.DataFrame, codes: list[str], train_prevalence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per record: index of its dominant statement (-1 if none) and of its dominant superclass (-1 if none).

    Dominant statement (pre-registered 17 Dec 2026): the highest PTB-XL likelihood among the record's statements; ties
    go to the statement that is rarer in folds 1-8 (more specific); then alphabetical. Dominant superclass: the
    diagnostic class of the highest-likelihood diagnostic statement (same tie rule), -1 if the record has none."""
    col = {c: j for j, c in enumerate(codes)}
    diag_class = scp["diagnostic_class"].where(scp.get("diagnostic", 0) == 1)
    sup_idx = {s: k for k, s in enumerate(SUPERCLASSES)}
    dom = np.full(len(meta), -1, np.int16)
    sup = np.full(len(meta), -1, np.int16)
    for i, sc in enumerate(meta["scp_codes"]):
        cand = [(-float(v), float(train_prevalence[col[c]]), c) for c, v in sc.items() if c in col]
        if cand:
            dom[i] = col[min(cand)[2]]
        dcand = [t for t in cand if isinstance(diag_class.get(t[2]), str) and diag_class.get(t[2]) in sup_idx]
        if dcand:
            sup[i] = sup_idx[diag_class[min(dcand)[2]]]
    return dom, sup


def statement_group(scp: pd.DataFrame, code: str) -> str:
    """Which group a statement belongs to for calibration curves: its diagnostic superclass, else form or rhythm."""
    row = scp.loc[code]
    if row.get("diagnostic", 0) == 1 and isinstance(row.get("diagnostic_class"), str):
        return str(row["diagnostic_class"])
    if row.get("rhythm", 0) == 1:
        return "rhythm"
    return "form"


def noted_noise(meta: pd.DataFrame) -> np.ndarray:
    """True where PTB-XL's own annotators noted drift, noise, burst noise or electrode problems."""
    cols = [c for c in NOISE_COLUMNS if c in meta.columns]
    if not cols:
        return np.zeros(len(meta), bool)
    noted = lambda v: isinstance(v, str) and v.strip() != ""
    return meta[cols].map(noted).any(axis=1).to_numpy()


def record_table(meta: pd.DataFrame, scp: pd.DataFrame, codes: list[str]) -> dict:
    """Everything per record the evidence files need, aligned with meta's order."""
    folds = meta["strat_fold"].to_numpy()
    y = multi_hot(meta, codes)
    train_prev = y[folds <= 8].mean(axis=0)
    dom, sup = dominant(meta, scp, codes, train_prev)
    age = meta["age"].to_numpy(float)
    return {"ecg_id": meta.index.to_numpy(), "fold": folds, "y": y, "likelihood": likelihoods(meta, codes),
            "age": age, "age_band": np.array([age_band(a) for a in age], object),
            "sex": np.array([sex_name(s) for s in meta["sex"]], object),
            "validated_by_human": meta.get("validated_by_human", pd.Series(True, index=meta.index)).fillna(False)
            .astype(bool).to_numpy(), "noted_noise": noted_noise(meta), "dominant": dom, "superclass": sup,
            "train_positives": y[folds <= 8].sum(axis=0)}
