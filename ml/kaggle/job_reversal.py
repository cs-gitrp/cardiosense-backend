"""Kaggle CPU job: validate the limb-electrode reversal checks on PTB-XL (see reversal_eval.py)."""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.reversal_eval import run  # noqa: E402

rep = run("/kaggle/working/results", workers=os.cpu_count() or 4)
print({k: rep[k] for k in ("chosen", "test", "test_by_rhythm")}, flush=True)
