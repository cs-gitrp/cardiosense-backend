"""The classical reader's measurements and the textbook rules' verdicts for every PTB-XL record, through the served
path (kaggle/job_classical_features.py). Labels are not read here."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import criteria
from . import features as F

VERDICT = {criteria.MET: 1, criteria.NOT_MET: 0, criteria.NA: -1}
RULE_CODES = tuple(criteria.STATEMENT_RULES)


def _verdicts(morph, m, sex, age) -> np.ndarray:
    v = criteria.statement_verdicts(criteria.evaluate(morph, m, sex, age))
    return np.array([VERDICT[v[c]] for c in RULE_CODES], np.int8)


def one(args) -> dict:
    ecg_id, hea, sex, age = args
    from ..delineation.measure_learned import measure_learned
    from ..io.readers import read_ecg
    from ..measure import quality

    none = np.full(len(F.NAMES), np.nan, np.float32), np.full(len(RULE_CODES), -1, np.int8)
    try:
        h = Path(hea)
        ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
        sig, fs = criteria.measurement_signal(ecg)
        m = measure_learned(sig, int(fs))
        q = quality(sig, int(fs))
        morph = criteria.morphology(sig, fs, m, q)
        t0 = time.perf_counter()
        r = F.extract(sig, fs, m, q)
        dt = time.perf_counter() - t0
        return {"ecg_id": ecg_id, "ok": r["ok"], "reason": r.get("reason"), "x": F.vector(r["values"]) if r["ok"] else none[0],
                "rules": _verdicts(morph, m, sex, age), "rules_unknown": _verdicts(morph, m, None, None), "seconds": dt}
    except Exception as e:  # counted, never silently dropped
        return {"ecg_id": ecg_id, "ok": False, "reason": f"error {type(e).__name__}: {e}"[:160], "x": none[0],
                "rules": none[1], "rules_unknown": none[1], "seconds": np.nan}


def run(root: str | Path, out: str | Path, workers: int = 4, limit: int | None = None) -> dict:
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    if limit:
        meta = meta.iloc[:limit]
    age = lambda v: None if pd.isna(v) else 90.0 if float(v) >= 300 else float(v)  # 90 and over is stored as 300
    sex = lambda v: {0: "m", 1: "f"}.get(int(v)) if pd.notna(v) else None
    jobs = [(int(i), str(root / (meta.at[i, "filename_hr"] + ".hea")), sex(meta.at[i, "sex"]), age(meta.at[i, "age"]))
            for i in meta.index]
    t0, rows = time.time(), []
    with ProcessPoolExecutor(workers) as pool:
        for k, r in enumerate(pool.map(one, jobs, chunksize=16)):
            rows.append(r)
            if (k + 1) % 2000 == 0:
                print(f"{k + 1}/{len(jobs)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(out / "features.npz", ecg_id=np.array([r["ecg_id"] for r in rows], np.int64),
                        ok=np.array([r["ok"] for r in rows]), x=np.stack([r["x"] for r in rows]),
                        rules=np.stack([r["rules"] for r in rows]), rules_unknown=np.stack([r["rules_unknown"] for r in rows]),
                        names=np.array(F.NAMES), rule_codes=np.array(RULE_CODES))
    secs = np.array([r["seconds"] for r in rows], float)
    rep = {"n": len(rows), "read": int(sum(r["ok"] for r in rows)), "feature_version": F.VERSION, "features": len(F.NAMES),
           "not_read": pd.Series([r["reason"] for r in rows if not r["ok"]], dtype=object).value_counts().to_dict(),
           "extract_ms_median": round(1000 * float(np.nanmedian(secs)), 1),
           "extract_ms_p95": round(1000 * float(np.nanpercentile(secs, 95)), 1), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "features_report.json").write_text(json.dumps(rep, indent=1))
    return rep
