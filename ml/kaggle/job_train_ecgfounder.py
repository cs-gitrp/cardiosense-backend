"""Kaggle GPU job: fine-tune ECGFounder (NEJM AI 2025, MIT) on all 71 statements and on superdiagnostic."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.runner import run_plan  # noqa: E402

run_plan([
    {"task": "superdiagnostic", "arch": "ecgfounder", "seed": 0, "epochs": 15, "batch_size": 32, "lr": 1e-3},
    {"task": "all", "arch": "ecgfounder", "seed": 0, "epochs": 15, "batch_size": 32, "lr": 1e-3},
], budget_hours=11.0)
