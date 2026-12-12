"""Kaggle job (CPU, internet): build the delineation data set.

For every PTB-XL 1.0.3 record: our 12-lead median beat (delineation/beat.py, the product's own code). For folds 1-9:
GE 12SL's median beat from PTB-XL+ 1.0.1 (CC BY 4.0), aligned to ours to move 12SL's global fiducials into our frame.
Fold 10 gets no boundary labels. Writes /kaggle/working/delin/{delin_data.npz, 12sl_global.csv, unig_global.csv,
delin_data.json}.
"""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.delineation.dataset import build  # noqa: E402

build(out="/kaggle/working/delin", limit=int(os.environ.get("DELIN_LIMIT", "0")) or None)
