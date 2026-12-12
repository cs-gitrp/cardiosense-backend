"""Kaggle CPU notebook: the quality gate against real model harm, with a high-pass arm and per-record harm."""
# %% [markdown]
# # Does the quality gate refuse what actually hurts the model?
#
# PTB-XL fold 10 (2158 records) is damaged at rising levels (white noise, 50 Hz mains, muscle-like noise, baseline
# wander, leads off). For every level: the quality gate's verdicts at 500 Hz, and the two pilot models' readings at
# 100 Hz after the same resampling the API uses.
#
# Two questions beyond the first run (12 Dec 2026, which found the gate blind to baseline wander):
#
# 1. **High-pass arm**: does removing wander (0.5 Hz high-pass) before the model undo its harm, and what does that
#    cost on clean records?
# 2. **Per record**: when the gate refuses a record, did that record's reading actually change (any statement's
#    probability moving by more than 0.10)?

# %% Setup
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = "/kaggle/working/results"
NAME = "quality_gate_vs_model_highpass"

# %% Verify inputs: the pilot models (plain 100 Hz scratch models only, each run once)
found = {}
# a dataset's folders may or may not keep a "runs/" prefix on Kaggle, so search for the run folders themselves
for p in sorted(glob.glob("/kaggle/input/**/superdiagnostic_*_s0/model.pt", recursive=True)):
    d = Path(p).parent
    if "ecgfounder" not in d.name and "masked" not in d.name:
        found.setdefault(d.name, d)
runs = list(found.values())
if not runs:
    raise SystemExit("no pilot model runs attached (expected superdiagnostic_<arch>_s0/model.pt)")
print("models     :", [r.name for r in runs])
print("PTB-XL     :", glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[:1])
print("code build :", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())

# %% Run (23 damage levels x 2158 records; one line per level below)
from cardiosense_ml.quality_calibrate import run  # noqa: E402

t0 = time.time()
rep = run(runs, OUT, workers=os.cpu_count() or 4, name=NAME, with_highpass=True)
print(f"done in {(time.time() - t0) / 60:.1f} min")

# %% [markdown]
# ## Results

# %% Per damage level: model harm, harm with high-pass first, and what the gate did
import pandas as pd  # noqa: E402
from IPython.display import Image, display  # noqa: E402

cols = ["damage", "level", "macro_auc", "auc_drop", "auc_drop_highpass", "harmful", "gate_refused", "gate_warned",
        "records_changed", "refused_when_changed", "refused_when_unchanged"]
display(pd.DataFrame(rep["rows"])[cols].round(4))
print("clean macro AUC:", round(rep["clean_macro_auc"], 4), "| gate agreement:", round(rep["gate_agreement"], 3))

# %% Per record: the gate as a detector of changed readings
display(pd.Series(rep["per_record"]))

# %% Figure
display(Image(filename=f"{OUT}/figures/quality/{NAME.replace('quality_', '')}.png"))
