"""Kaggle CPU job: lead-presence-aware browser model (resnet1d_wang, 71 statements, masked), seeds 0 and 1."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.runner import run_plan  # noqa: E402

run_plan([{"task": "all", "arch": "resnet1d_wang", "seed": s, "epochs": 50, "patience": 8, "num_workers": 3,
           "masked": True} for s in (0, 1)], budget_hours=11.0)
