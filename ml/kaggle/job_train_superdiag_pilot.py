"""Kaggle GPU job, pilot: the three scratch architectures on superdiagnostic (timing + sanity), one seed each."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.runner import run_plan  # noqa: E402

run_plan([
    {"task": "superdiagnostic", "arch": "xresnet1d101", "seed": 0, "epochs": 50},
    {"task": "superdiagnostic", "arch": "inception1d", "seed": 0, "epochs": 50},
    {"task": "superdiagnostic", "arch": "resnet1d_wang", "seed": 0, "epochs": 50},
])
