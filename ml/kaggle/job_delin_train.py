"""Kaggle job (CPU): train the delineation U-Net on folds 1-8 against 12SL, choose the epoch on fold 9.

Input: the output of cardiosense-delin-data (kernel source). Fold 10 is never loaded. Writes
/kaggle/working/delin_train/{model/delinnet.pt, delin_train.json, fold9_boundaries.csv, figures/}.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.delineation.train import run  # noqa: E402

data = os.path.dirname(glob.glob("/kaggle/input/**/delin_data.npz", recursive=True)[0])
run(data, "/kaggle/working/delin_train", threads=os.cpu_count() or 4)
