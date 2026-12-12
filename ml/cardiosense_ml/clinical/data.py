"""UCI Heart Disease (Cleveland, Hungary, Switzerland, VA Long Beach): loader, feature schema, form validation.

The schema keeps the ORIGINAL UCI encodings (cp 1-4, thal 3/6/7, slope 1-3, restecg 0-2). The old web form sent
0-based chest pain and 1/2/3 thal codes, which the model silently misread; `encode_form` exists so that can't
happen again: it takes human-friendly labels (or the original codes), checks every value and refuses anything it
can't place, listing every problem at once.

Source: Janosi, Steinbrunn, Pfisterer, Detrano (1988), UCI Machine Learning Repository, CC BY 4.0.
"""
from __future__ import annotations

import math
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
HOSPITALS = ("cleveland", "hungarian", "switzerland", "va")
HOSPITAL_NAMES = {
    "cleveland": "Cleveland Clinic Foundation",
    "hungarian": "Hungarian Institute of Cardiology, Budapest",
    "switzerland": "University Hospitals Zurich and Basel",
    "va": "VA Medical Center, Long Beach",
}
RAW_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope",
               "ca", "thal", "num"]


@dataclass(frozen=True)
class Feature:
    name: str                       # column name the model uses (UCI name)
    alias: str                      # key a web form may use instead
    label: str                      # what a person reads
    kind: str                       # "numeric" | "binary" | "categorical"
    unit: str = ""
    codes: dict[int, str] = field(default_factory=dict)   # original UCI code -> human label
    limits: tuple[float, float] | None = None              # outside: refused (implausible or out of scope)
    integer: bool = False
    required: bool = False
    synonyms: dict[str, int] = field(default_factory=dict)  # extra accepted spellings -> code
    note: str = ""


SCHEMA: tuple[Feature, ...] = (
    Feature("age", "age", "Age", "numeric", "years", limits=(18, 100), required=True,
            note="Adults only: the four studies enrolled ages 28-77."),
    Feature("sex", "sex", "Sex", "binary", codes={0: "female", 1: "male"}, required=True,
            synonyms={"f": 0, "woman": 0, "m": 1, "man": 1}),
    Feature("cp", "chest_pain", "Chest pain type", "categorical",
            codes={1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"},
            required=True, synonyms={"typical": 1, "atypical": 2, "non-anginal": 3, "non anginal pain": 3},
            note="UCI code 4 = asymptomatic: referred for angiography without chest pain (for another reason). "
                 "Codes are 1-4, not 0-3."),
    Feature("trestbps", "resting_bp", "Resting systolic blood pressure", "numeric", "mmHg", limits=(60, 260),
            note="0 in the source files means 'not recorded'."),
    Feature("chol", "cholesterol", "Serum total cholesterol", "numeric", "mg/dl", limits=(70, 800),
            note="0 in the source files means 'not recorded' (all of Switzerland)."),
    Feature("fbs", "fasting_blood_sugar_high", "Fasting blood sugar > 120 mg/dl", "binary",
            codes={0: "no", 1: "yes"}),
    Feature("restecg", "resting_ecg", "Resting ECG", "categorical",
            codes={0: "normal", 1: "st-t wave abnormality", 2: "left ventricular hypertrophy"},
            synonyms={"st-t abnormality": 1, "st-t": 1, "lvh": 2}),
    Feature("thalach", "max_heart_rate", "Maximum heart rate on exercise test", "numeric", "bpm",
            limits=(50, 250)),
    Feature("exang", "exercise_angina", "Angina brought on by exercise", "binary", codes={0: "no", 1: "yes"}),
    Feature("oldpeak", "st_depression", "ST depression on exercise relative to rest", "numeric", "mm",
            limits=(-5, 10), note="Negative values (ST elevation) occur in the Swiss and VA data."),
    Feature("slope", "st_slope", "Slope of the peak exercise ST segment", "categorical",
            codes={1: "upsloping", 2: "flat", 3: "downsloping"}),
    Feature("ca", "major_vessels", "Major vessels coloured by fluoroscopy", "numeric", "count", limits=(0, 3),
            integer=True, note="Recorded almost only at Cleveland."),
    Feature("thal", "thallium_scan", "Thallium stress scan", "categorical",
            codes={3: "normal", 6: "fixed defect", 7: "reversible defect"},
            synonyms={"reversable defect": 7, "reversible": 7, "fixed": 6}),
)
FEATURES = [f.name for f in SCHEMA]
BY_NAME = {f.name: f for f in SCHEMA}
BY_ALIAS = {f.alias: f for f in SCHEMA}
NUMERIC = [f.name for f in SCHEMA if f.kind == "numeric"]
BINARY = [f.name for f in SCHEMA if f.kind == "binary"]
CATEGORICAL = [f.name for f in SCHEMA if f.kind == "categorical"]
_MISSING_WORDS = {"", "unknown", "not known", "missing", "na", "n/a", "none given"}


class InputError(ValueError):
    """Raised with every problem found in a form, one per line."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().replace("_", " "))


def _labels(f: Feature) -> dict[str, int]:
    out = {_norm(v): k for k, v in f.codes.items()}
    out.update({_norm(k): v for k, v in f.synonyms.items()})
    if f.kind == "binary" and f.name != "sex":
        out.update({"false": 0, "true": 1, "n": 0, "y": 1})
    return out


def _parse(f: Feature, value: Any, uci_codes: bool = False) -> float:
    """One value -> model code. NaN means 'not given'. Raises ValueError with a readable message.

    Multi-level fields (chest pain, resting ECG, ST slope, thallium) take numeric codes only when uci_codes=True:
    the old CardioSense form sent the same keys with different codes (cp 0-3, thal 1-3), and cp 3 or thal 3 are
    valid in both schemes, so a bare number can't be trusted to mean the UCI code.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    if isinstance(value, str) and _norm(value) in _MISSING_WORDS:
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        if f.kind != "binary" or f.name == "sex":
            raise ValueError(f"{f.alias}: true/false is not a valid {f.label.lower()}")
        return float(bool(value))
    if f.kind in ("binary", "categorical"):
        if isinstance(value, str):
            key = _norm(value)
            table = _labels(f)
            if key in table:
                return float(table[key])
            try:
                value = float(value)
            except ValueError:
                allowed = ", ".join(f"'{v}'" for v in f.codes.values())
                raise ValueError(f"{f.alias}: '{value}' is not one of {allowed}") from None
        if f.kind == "categorical" and not uci_codes:
            allowed = ", ".join(f"'{v}'" for v in f.codes.values())
            raise ValueError(f"{f.alias}: give the label ({allowed}), not the number {value!r}; numeric codes are "
                             "accepted only with uci_codes=True (original UCI coding)")
        if not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
            raise ValueError(f"{f.alias}: {value!r} is not a valid value")
        if float(value) != int(value) or int(value) not in f.codes:
            allowed = ", ".join(f"{k} ({v})" for k, v in f.codes.items())
            raise ValueError(f"{f.alias}: code {value!r} is not one of {allowed}")
        return float(int(value))
    # numeric
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            raise ValueError(f"{f.alias}: '{value}' is not a number") from None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{f.alias}: {value!r} is not a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{f.alias}: {value} is not a finite number")
    if f.integer and value != int(value):
        raise ValueError(f"{f.alias}: must be a whole number, got {value}")
    lo, hi = f.limits
    if not lo <= value <= hi:
        unit = f" {f.unit}" if f.unit and f.unit != "count" else ""
        raise ValueError(f"{f.alias}: {value:g}{unit} is outside the accepted range {lo:g}-{hi:g}{unit}")
    return value


def encode_form(form: Mapping[str, Any], uci_codes: bool = False) -> dict[str, float]:
    """Human-friendly form (aliases or UCI names) -> {UCI name: code or NaN}.

    Multi-level fields take their labels ('asymptomatic', 'reversible defect'); the original UCI numeric codes are
    accepted only with uci_codes=True. Yes/no fields and sex also take 0/1 (the same in every scheme).

    Unknown keys, a field given twice (alias and UCI name), out-of-range numbers, unknown labels/codes and missing
    required fields (age, sex, chest_pain) are all refused together in one InputError.
    """
    if not isinstance(form, Mapping):
        raise InputError([f"expected a mapping of field -> value, got {type(form).__name__}"])
    problems, out, seen = [], {}, {}
    for key, value in form.items():
        f = (BY_NAME.get(key) or BY_ALIAS.get(key)) if isinstance(key, str) else None
        if f is None:
            problems.append(f"unknown field {key!r} (expected one of: {', '.join(BY_ALIAS)})")
            continue
        if f.name in seen:
            problems.append(f"{f.alias}: given twice (as {seen[f.name]!r} and {key!r})")
            continue
        seen[f.name] = key
        try:
            out[f.name] = _parse(f, value, uci_codes)
        except ValueError as e:
            problems.append(str(e))
        except OverflowError:  # e.g. 10**400: no float holds it
            problems.append(f"{f.alias}: the number is far outside the accepted range")
    for f in SCHEMA:
        out.setdefault(f.name, np.nan)
        if f.required and np.isnan(out[f.name]) and not any(p.startswith(f"{f.alias}:") for p in problems):
            problems.append(f"{f.alias}: required")
    if problems:
        raise InputError(problems)
    return {name: out[name] for name in FEATURES}


def encoding_table() -> list[dict[str, str]]:
    """Rows for the model card: field, UCI name, unit or codes, accepted range."""
    rows = []
    for f in SCHEMA:
        if f.codes:
            values = "; ".join(f"{k} = {v}" for k, v in f.codes.items())
        else:
            values = f"{f.limits[0]:g} to {f.limits[1]:g} {f.unit}".strip()
        rows.append({"form_field": f.alias, "uci_name": f.name, "meaning": f.label, "values": values,
                     "required": "yes" if f.required else "no", "note": f.note})
    return rows


# ---------------------------------------------------------------- loader

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "cardiosense-ml"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download(folder: str | Path, fetch: Callable[[str], bytes] = _fetch) -> list[Path]:
    """Fetch the four processed.*.data files into folder (only the ones not already there)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    got = []
    for h in HOSPITALS:
        path = folder / f"processed.{h}.data"
        if not path.exists():
            data = fetch(UCI_URL + path.name)
            if data.count(b"\n") < 50:
                raise RuntimeError(f"{path.name}: download looks wrong ({len(data)} bytes)")
            path.write_bytes(data)
            got.append(path)
    return got


def load(folder: str | Path, allow_download: bool = True) -> tuple[pd.DataFrame, dict]:
    """Read the four hospitals -> (frame, report).

    frame: FEATURES (float, NaN = not recorded) + hospital + num (0-4) + y (num > 0); exact duplicate rows dropped.
    report: rows per hospital, zeros recoded as missing, duplicates dropped, missing rate per hospital.
    """
    folder = Path(folder)
    missing = [h for h in HOSPITALS if not (folder / f"processed.{h}.data").exists()]
    if missing:
        if not allow_download:
            raise FileNotFoundError(f"{folder}: missing processed.{{{','.join(missing)}}}.data")
        download(folder)
    parts = []
    for h in HOSPITALS:
        d = pd.read_csv(folder / f"processed.{h}.data", header=None, names=RAW_COLUMNS, na_values="?",
                        skipinitialspace=True)
        d = d.apply(pd.to_numeric, errors="raise").astype(float)
        d.insert(len(d.columns), "hospital", h)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    zeros = {c: int((df[c] == 0).sum()) for c in ("chol", "trestbps")}
    for c in zeros:
        df.loc[df[c] == 0, c] = np.nan
    problems = []
    for f in SCHEMA:
        v = df[f.name].dropna()
        if f.codes:
            bad = v[~v.isin(list(f.codes))]
        else:
            bad = v[(v < f.limits[0]) | (v > f.limits[1])]
        if len(bad):
            problems.append(f"{f.name}: unexpected values {sorted(set(bad))[:5]}")
    bad_num = df.num[~df.num.isin([0, 1, 2, 3, 4])]
    if len(bad_num):
        problems.append(f"num: unexpected values {sorted(set(bad_num))[:5]}")
    if problems:
        raise ValueError("UCI files do not match the documented encodings: " + "; ".join(problems))
    dup = df.duplicated(keep="first")
    dups = [{"hospital": df.hospital[i], "row_in_file": int(i - df.index[df.hospital == df.hospital[i]][0] + 1)}
            for i in df.index[dup]]
    rows_read = df.hospital.value_counts().reindex(HOSPITALS).astype(int).to_dict()
    df = df[~dup].reset_index(drop=True)
    df["num"] = df.num.astype(int)
    df["y"] = (df.num > 0).astype(int)
    report = {
        "rows_read": int(sum(rows_read.values())),
        "rows_read_by_hospital": rows_read,
        "zero_recoded_as_missing": zeros,
        "exact_duplicates_dropped": dups,
        "rows": int(len(df)),
        "rows_by_hospital": df.hospital.value_counts().reindex(HOSPITALS).astype(int).to_dict(),
        "disease_rate_by_hospital": {h: float(df.y[df.hospital == h].mean()) for h in HOSPITALS},
        "disease_rate": float(df.y.mean()),
        "male_rate_by_hospital": {h: float(df.sex[df.hospital == h].mean()) for h in HOSPITALS},
        "male_rate": float(df.sex.mean()),
        "age_range": [float(df.age.min()), float(df.age.max())],
        "missing_rate_by_hospital": {
            h: {c: float(df.loc[df.hospital == h, c].isna().mean()) for c in FEATURES} for h in HOSPITALS},
    }
    return df, report
