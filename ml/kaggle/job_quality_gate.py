"""Kaggle job (CPU): validate the signal-quality gate on PTB-XL fold 10."""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.quality_eval import run  # noqa: E402

run(out="/kaggle/working/results")
