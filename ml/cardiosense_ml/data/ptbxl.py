"""PTB-XL: metadata, label tasks, official folds and signal loading.

Label tasks follow the PTB-XL benchmark (Strodthoff et al., IEEE JBHI 2021):
  all, diagnostic, subdiagnostic, superdiagnostic, form, rhythm.
The legacy task reproduces the original CardioSense ECG branch exactly:
  binary NORM-only (0) vs any other diagnostic superclass (1), on the
  GroupShuffleSplit 70/15/15 split by patient with seed 42 (Notebook 08b).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .wfdb_lite import read_record

TASKS = ("all", "diagnostic", "subdiagnostic", "superdiagnostic", "form", "rhythm")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def find_root(start: str | Path) -> Path:
    """Locate the folder holding ptbxl_database.csv (Kaggle mounts nest it)."""
    start = Path(start)
    if (start / "ptbxl_database.csv").exists():
        return start
    hits = sorted(start.rglob("ptbxl_database.csv"))
    if not hits:
        raise FileNotFoundError(f"ptbxl_database.csv not found under {start}")
    return hits[0].parent


@dataclass
class PTBXL:
    root: Path
    meta: pd.DataFrame
    scp: pd.DataFrame

    @classmethod
    def load(cls, path: str | Path) -> "PTBXL":
        root = find_root(path)
        meta = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
        meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
        scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
        return cls(root, meta, scp)

    @property
    def version(self) -> str:
        name = self.root.name
        return name.rsplit("-", 1)[-1] if name[-1].isdigit() else "unknown"

    # ---------------------------------------------------------------- labels
    def labels(self, task: str) -> tuple[pd.DataFrame, list[str]]:
        """Multi-hot labels for a benchmark task; records with no label are dropped."""
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        scp = self.scp
        if task == "all":
            keep = set(scp.index)
            mapper = lambda code: [code]
        elif task in ("diagnostic", "form", "rhythm"):
            keep = set(scp.index[scp[task] == 1])
            mapper = lambda code: [code]
        else:
            col = "diagnostic_subclass" if task == "subdiagnostic" else "diagnostic_class"
            diag = scp[scp.diagnostic == 1]
            keep = set(diag.index)
            mapper = lambda code: [diag.loc[code, col]]
        per_record = self.meta["scp_codes"].apply(
            lambda codes: sorted({lab for c in codes if c in keep for lab in mapper(c) if isinstance(lab, str)})
        )
        per_record = per_record[per_record.map(len) > 0]
        classes = sorted({lab for labs in per_record for lab in labs})
        col = {c: j for j, c in enumerate(classes)}
        arr = np.zeros((len(per_record), len(classes)), dtype=np.int8)
        for i, labs in enumerate(per_record):
            arr[i, [col[c] for c in labs]] = 1
        return pd.DataFrame(arr, index=per_record.index, columns=classes), classes

    def legacy_binary(self) -> pd.Series:
        """Original CardioSense target: 0 if the only diagnostic superclass is NORM, else 1."""
        diag = self.scp[self.scp.diagnostic == 1]["diagnostic_class"]
        sup = self.meta["scp_codes"].apply(lambda codes: sorted({diag[c] for c in codes if c in diag.index}))
        sup = sup[sup.map(len) > 0]
        return sup.apply(lambda s: 0 if s == ["NORM"] else 1).astype(np.int8)

    # ---------------------------------------------------------------- splits
    def official_split(self, ids: pd.Index) -> dict[str, pd.Index]:
        """Recommended folds: train 1-8, validation 9, test 10 (patient-disjoint)."""
        folds = self.meta.loc[ids, "strat_fold"]
        return {
            "train": ids[folds.le(8).values],
            "val": ids[folds.eq(9).values],
            "test": ids[folds.eq(10).values],
        }

    def legacy_split(self, ids: pd.Index, seed: int = 42) -> dict[str, pd.Index]:
        """Notebook 08b split: GroupShuffleSplit by patient, 70% train, then 50/50 val/test."""
        from sklearn.model_selection import GroupShuffleSplit

        groups = self.meta.loc[ids, "patient_id"].to_numpy()
        dummy = np.zeros(len(ids))
        tr, rest = next(GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed).split(dummy, dummy, groups))
        va, te = next(
            GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed).split(dummy[rest], dummy[rest], groups[rest])
        )
        return {"train": ids[tr], "val": ids[rest[va]], "test": ids[rest[te]]}

    # ---------------------------------------------------------------- signals
    def signals(self, ids, rate: int = 100, cache: str | Path | None = None) -> np.ndarray:
        """Signals in mV, shape [n, samples, 12]. Optional .npy cache keyed by ids and rate."""
        ids = list(ids)
        cache_file = None
        if cache is not None:
            key = abs(hash((tuple(ids), rate))) % 10**12
            cache_file = Path(cache) / f"ptbxl_{self.version}_{rate}hz_{len(ids)}_{key}.npy"
            if cache_file.exists():
                return np.load(cache_file, mmap_mode="r")
        col = "filename_lr" if rate == 100 else "filename_hr"
        out = np.stack([read_record(self.root / self.meta.loc[i, col])[0] for i in ids]).astype(np.float32)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, out)
        return out


def zscore_per_record(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Legacy preprocessing (Notebooks 07/08b): each lead of each record to mean 0, sd 1."""
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + eps)
