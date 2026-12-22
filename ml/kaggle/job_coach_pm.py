"""Kaggle CPU job (internet on): PM-ECG-ID's real captures and truths (Zenodo 13617673, GPL-3.0-or-later; evaluation
only), taken out of the 34 GB archive by HTTP range requests (coach/dataset.fetch_pm), so the GPU labelling job does
not spend GPU time downloading. Output /kaggle/working/pm: data/ (metadata.csv, leads.npz, rhythms.npz) and the seven
photos_* folders."""
import glob
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision.coach import dataset  # noqa: E402

root = dataset.fetch_pm("/kaggle/working/pm")
items = dataset.pm_items(root)
truth = dataset.pm_truth(root, items)  # checks every truth now, not on the GPU
print(len(items), "pictures of", len(truth), "ECGs;", round((time.time() - T0) / 60, 1), "min")
