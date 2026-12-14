"""Kaggle CPU notebook: the light model (resnet1d_wang, 71 statements) retrained with simulated baseline wander."""
# %% [markdown]
# # Light model, trained with baseline wander (seeds 0, 1, 2)
#
# Baseline wander was the most harmful recording problem in the gate-vs-harm tests, and filtering it out (0.5 Hz
# high-pass) distorts the ST segment. So the model learns to ignore it instead: half of the training records get
# simulated wander (`train.augment_wander`: 1-3 components at 0.05-0.6 Hz, different in each lead, plus drift,
# up to 2.5 mV). Same recipe as the served light model otherwise; the epoch is chosen on fold 9.

# %% Setup and inputs
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
print("code build:", open(glob.glob("/kaggle/input/**/cardiosense_ml/BUILD", recursive=True)[0]).read().strip(),
      "| CPU cores", os.cpu_count())
from cardiosense_ml.runner import run_plan  # noqa: E402

# %% Train (one line per epoch below)
run_plan([{"task": "all", "arch": "resnet1d_wang", "seed": s, "epochs": 50, "patience": 8, "num_workers": 3,
           "wander": 0.5, "tag": "wander"} for s in (0, 1, 2,)], budget_hours=11.5)
