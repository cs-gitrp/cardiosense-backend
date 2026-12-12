"""Kaggle job: rebuild the original ECG branch's test numbers from raw PTB-XL 1.0.1.

Inputs (attached Kaggle datasets): the code bundle (chandan294/cardiosense-ml-src)
and PTB-XL 1.0.1 (khyeh0719/ptb-xl-dataset). Output: /kaggle/working/results/*.json
"""
import glob
import os
import subprocess
import sys

bundle = os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])
ml_root = os.path.dirname(bundle)
ptbxl = os.path.dirname(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0])
print("code:", ml_root, "| data:", ptbxl, flush=True)
sys.exit(subprocess.call(
    [sys.executable, "-m", "cardiosense_ml", "reproduce-legacy", "--data", ptbxl,
     "--out", "/kaggle/working/results", "--cache", "/kaggle/working/cache"],
    cwd=ml_root,
))
