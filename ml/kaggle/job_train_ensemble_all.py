"""Kaggle GPU job: the product model - xresnet1d101 on all 71 statements, 5 seeds (a deep ensemble)."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.runner import run_plan  # noqa: E402

run_plan([{"task": "all", "arch": "xresnet1d101", "seed": s, "epochs": 50} for s in range(5)], budget_hours=11.0)
