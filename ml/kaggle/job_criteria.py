"""Kaggle CPU notebook: validate the textbook criteria (criteria.py) on PTB-XL folds 10 and 9 (criteria_eval.py)."""
# %% [markdown]
# # Textbook criteria vs PTB-XL's cardiologists
#
# Each rule (bundle branch blocks, fascicular blocks, axis, LVH/RVH voltage, low voltage, PR, QTc, Q waves and ST
# deviation by territory) uses the **published** thresholds (AHA/ACCF/HRS 2009; Fourth Universal Definition of MI),
# fixed before any data were seen. Every record goes through the served path (reader, resampling, learned
# measurements, quality check). Fold 10 is the report; fold 9 is shown alongside (nothing is tuned on either).

# %% Setup
import glob
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = "/kaggle/working/results"
print("code bundle :", CODE, "| build", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip())
db = glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
assert db, "PTB-XL is not attached"
print("PTB-XL      :", os.path.dirname(db[0]), "| CPU cores", os.cpu_count())

# %% Run (about 4,400 records; a few minutes per fold)
from cardiosense_ml.criteria_eval import run  # noqa: E402

t0 = time.time()
rep = run(OUT, workers=os.cpu_count() or 4)
print(f"done in {(time.time() - t0) / 60:.1f} min")

# %% Per rule, fold 10 (and fold 9)
import pandas as pd  # noqa: E402

for fold in ("10", "9"):
    f = rep["folds"][fold]
    print(f"fold {fold}: {f['n_records']} records, {f['n_failed']} failed, morphology unavailable {f['n_morphology_unavailable']}")
    cols = ["n_positive", "coverage", "sensitivity", "sensitivity_ci95", "specificity", "ppv", "ppv_ci95"]
    display(pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in f["rules"].items()}).T)  # noqa: F821

# %% Amplitudes against GE 12SL (fold 10)
display(pd.DataFrame(rep["folds"]["10"]["amplitudes_vs_12sl"]).T)  # noqa: F821
