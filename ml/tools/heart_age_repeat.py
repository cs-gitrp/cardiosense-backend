"""How much heart age moves between two ECGs of the same person (PTB-XL fold 10, the model's own predictions there).

  python ml/tools/heart_age_repeat.py <ptbxl_database.csv> <predictions_ptbxl_fold10.npz>   -> ml/results/heart_age_repeat.json

Not pre-registered: a description, made after the heart-age test was read, and used for no choice. Consecutive recordings
of one person; the first pair per person in each time window, so nobody counts twice. The people are hospital patients:
for a healthy person the change may be smaller, and part of it may be real change in the heart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cardiosense_ml import results

WINDOWS = {"same_day": 1, "within_7_days": 7, "within_30_days": 30, "within_90_days": 90}


def main(csv: str, npz: str) -> None:
    d, z = pd.read_csv(csv), np.load(npz)
    k = d[(d.strat_fold == 10) & (d.age >= 16) & (d.age <= 89)].sort_values("ecg_id").reset_index(drop=True)
    if len(k) != len(z["age"]) or not np.allclose(k.age, z["age"]) or not ((k.sex == 0) == z["male"]).all():
        raise SystemExit("the predictions are not in this file's fold-10 order")
    k["est"], k["t"] = z["q"][:, 1], pd.to_datetime(k.recording_date)
    k = k.sort_values(["patient_id", "t"])
    g = k.groupby("patient_id")
    pairs = pd.DataFrame({"pid": k.patient_id, "days": g.t.diff().dt.total_seconds() / 86400, "diff": g.est.diff()}).dropna()
    out = {}
    rng = np.random.default_rng(0)
    for name, days in WINDOWS.items():
        a = pairs[pairs.days <= days].groupby("pid").head(1)["diff"].abs().to_numpy()
        boot = np.median(rng.choice(a, (5000, len(a))), axis=1)
        out[name] = {"people": len(a), "median_change_years": round(float(np.median(a)), 1),
                     "median_ci95": [round(float(v), 1) for v in np.percentile(boot, [2.5, 97.5])],
                     "p90_change_years": round(float(np.percentile(a, 90)), 1),
                     "share_over_5_years": round(float((a > 5).mean()), 2)}
    path = Path(__file__).resolve().parents[1] / "results" / "heart_age_repeat.json"
    path.write_text(json.dumps(results.stamp(
        {"source": "PTB-XL fold 10, heart-age-v1, consecutive ECGs of the same patient",
         "preregistered": False, "windows": out}), indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
