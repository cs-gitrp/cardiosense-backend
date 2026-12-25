"""Kaggle CPU notebook: the external validation again, keeping each record's answers, for an interval per hospital."""
# %% [markdown]
# # External validation of what CardioSense serves
#
# Hospitals the models never saw (PhysioNet/CinC 2020-2021 format): **Georgia** (US), **CPSC 2018** (China) and
# **Chapman-Shaoxing / Ningbo** (China). Each record is read exactly as an upload is, routed to the bundle that can
# read it (combined, light or partial), and given its full reading. No retraining, no tuning on these data.
# Up to 3000 records per dataset (fixed random sample). AUC per mapped statement on the records the product answered,
# and on all records (so declining cannot flatter the numbers); decline rate and reasons; wrong "likely" per record.

# %% Setup
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime", "wfdb"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = "/kaggle/working/results"

# %% Verify inputs
def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return Path(hits[0]) if hits else None


BUNDLES = [str(one(f"{b}/bundle.json").parent) for b in ("ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1")]
DATASETS = {k: v for k, v in {"georgia_us": one("Georgia"),
                               "cpsc2018_china": one("Training_WFDB") or one("cpsc_2018"),
                               "chapman_shaoxing_china": one("WFDB_ShaoxingUniv")}.items() if v is not None}
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())
print("bundles   :", BUNDLES)
print("datasets  :", {k: str(v) for k, v in DATASETS.items()})
assert len(DATASETS) == 3, "expected Georgia, CPSC and Shaoxing"

# %% Keep every record's answers (the published run kept only the summaries)
# The scoring code is called unchanged. This wraps its summary step to also save, for each record read: its labels, the
# probabilities for the mapped statements and whether the product answered. From those, one interval for a hospital's
# average can be measured by resampling whole ECGs, which the per-statement intervals cannot give.
import json  # noqa: E402
from cardiosense_ml import external_served as ES  # noqa: E402

KEPT, _summary = Path("/kaggle/working/records"), ES._summarise
KEPT.mkdir(parents=True, exist_ok=True)


def keep(name, heas, res, codes, col, *rest):
    ok = [r for r in res if "p" in r]
    np.savez_compressed(KEPT / f"{name}.npz", record=np.array([r["record"] for r in ok]), codes=np.array(codes),
                        y=np.array([r["y"] for r in ok], np.int8), p=np.stack([r["p"] for r in ok])[:, col],
                        answered=np.array([r["status"] != "refused" for r in ok]))
    return _summary(name, heas, res, codes, col, *rest)


ES._summarise = keep

# %% Run (one line per dataset)
from cardiosense_ml.external_served import run  # noqa: E402

report = run(BUNDLES, DATASETS, OUT, per_dataset=3000, workers=os.cpu_count() or 4)

REPORTS = [report]

# % Does this repeat give the published numbers?
PUBLISHED = {"georgia_us": 0.8751214874730502, "cpsc2018_china": 0.934335920954791, "chapman_shaoxing_china": 0.9096599313100585}
for rep in REPORTS:
    for name, d in rep["datasets"].items():
        print(f"{name}: macro {d['macro_auc_answered']:.4f} (published {PUBLISHED[name]:.4f}), answered {d['answered']:.4f}, "
              f"saved {len(np.load(KEPT / (name + '.npz'))['y'])} records")

# %% [markdown]
# ## Results

# %% Per dataset
import pandas as pd  # noqa: E402

rows = []
for name, d in report["datasets"].items():
    rows.append({"dataset": name, "read": f"{d.get('n_read')}/{d.get('n_files')}", "answered": d.get("answered"),
                 "macro AUC (answered)": d.get("macro_auc_answered"), "macro AUC (all)": d.get("macro_auc_all_records"),
                 "wrong likely / record": d.get("wrong_likely_per_record_mapped"),
                 "missed / record": d.get("missed_per_record_mapped"), "bundles": d.get("bundles_used")})
display(pd.DataFrame(rows))  # noqa: F821

# %% Per statement
per = {(n, s): v["auc_answered"] for n, d in report["datasets"].items() for s, v in d.get("statements", {}).items()}
display(pd.Series(per).unstack(0).round(3))  # noqa: F821
