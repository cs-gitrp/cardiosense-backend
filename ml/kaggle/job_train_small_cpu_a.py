"""Kaggle CPU job: the browser model (resnet1d_wang, all 71 statements), seeds 0, 1, 2. No GPU needed (small model)."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.runner import run_plan  # noqa: E402

run_plan([{"task": "all", "arch": "resnet1d_wang", "seed": s, "epochs": 50, "patience": 8, "num_workers": 3} for s in (0, 1, 2,)],
         budget_hours=11.0)
