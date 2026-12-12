"""Kaggle GPU job: the PTB-XL benchmark table - three scratch architectures on all six tasks, seed 0."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.runner import run_plan  # noqa: E402

TASKS = ["all", "diagnostic", "subdiagnostic", "superdiagnostic", "form", "rhythm"]
ARCHS = ["xresnet1d101", "inception1d", "resnet1d_wang"]
run_plan([{"task": t, "arch": a, "seed": 0, "epochs": 50} for t in TASKS for a in ARCHS], budget_hours=11.0)
