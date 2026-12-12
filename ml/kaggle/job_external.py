"""Kaggle GPU job: PTB-XL-trained 71-statement ensemble on other countries' hospitals, no retraining.

Inputs: code bundle, the ensemble job's output (kernel source), Georgia (US), CPSC 2018 (China),
Chapman-Shaoxing and Ningbo (China). Output: results/external_validation.json + forest plots.
"""
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.external import run_external  # noqa: E402


def first_dir(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return Path(hits[0]) if hits else None


runs = sorted(Path(p).parent for p in glob.glob("/kaggle/input/**/runs/all_xresnet1d101_s*/model.pt", recursive=True))
print("models:", [r.name for r in runs], flush=True)
datasets = {k: v for k, v in {
    "georgia_us": first_dir("Georgia"),
    "cpsc2018_china": first_dir("cpsc_2018"),
    "chapman_shaoxing_china": first_dir("WFDB_ShaoxingUniv"),
    "ningbo_china": first_dir("WFDB_Ningbo"),
}.items() if v is not None}
print("datasets:", {k: str(v) for k, v in datasets.items()}, flush=True)
report = glob.glob("/kaggle/input/**/ptbxl_all_xresnet1d101_ens*.json", recursive=True)
run_external(runs, datasets, Path(report[0]) if report else None, "/kaggle/working/results")
