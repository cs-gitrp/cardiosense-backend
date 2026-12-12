"""Kaggle job (CPU, internet): tune and validate the classical measurements against GE 12SL (PTB-XL+).

Tuning uses 600 random records from folds 1-8; the chosen settings are then reported once on fold 10.
Outputs results/measurements_vs_12sl.json and Bland-Altman figures.
"""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.measure_eval import run  # noqa: E402

run(out="/kaggle/working/results")
