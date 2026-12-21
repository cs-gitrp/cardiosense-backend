"""Kaggle CPU notebook: our own measurements for every PTB-XL record (classical/extract_ptbxl.py), as an upload is read."""
# %% [markdown]
# # The classical reader's measurements
#
# Every PTB-XL record goes through the same code the API runs on an upload: reader, resampling, learned wave boundaries,
# quality check, then `classical/features.py`. The textbook rules' verdicts are stored next to them (with and without
# sex and age). No label is read here. The rules of the experiment: `job_classical_reader.py`.

# %% Setup
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())
db = glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
assert db, "PTB-XL is not attached"

# %% Run (21,799 records)
import json  # noqa: E402

os.environ["OMP_NUM_THREADS"] = "1"
from cardiosense_ml.classical.extract_ptbxl import run  # noqa: E402

rep = run(os.path.dirname(db[0]), "/kaggle/working/classical", workers=os.cpu_count() or 4)
print(json.dumps(rep, indent=1))

# %% How many records each measurement is missing from
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

z = np.load("/kaggle/working/classical/features.npz")
x = z["x"][z["ok"]]
display(pd.DataFrame({"missing": np.isnan(x).mean(0), "p5": np.nanpercentile(x, 5, axis=0),  # noqa: F821
                      "median": np.nanmedian(x, axis=0), "p95": np.nanpercentile(x, 95, axis=0)},
                     index=z["names"]).round(3).sort_values("missing", ascending=False).head(40))
