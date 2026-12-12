"""Kaggle job: PTB-XL-trained 71-statement ensemble on other countries' hospitals, no retraining.

Inputs: code bundle, the training job output(s) and the evaluation job output (kernel sources), Georgia (US),
CPSC 2018 (China), Chapman-Shaoxing and Ningbo (China). Output: results/external_validation_<arch>.json + plots.
Kaggle datasets: physionet/georgia-12lead-ecg-challenge-database, physionet/china-physiological-signal-challenge-in-2018,
bjoernjostein/shaoxing-and-ningbo-first-hospital-database (all CinC 2020/2021 format, SNOMED labels).
The ensemble is the plain (not lead-presence-aware) one of the largest architecture attached: xresnet1d101 if
present, else resnet1d_wang (small enough for a CPU session).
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


found = {}
for arch in ("xresnet1d101", "inception1d", "resnet1d_wang"):
    for p in sorted(glob.glob(f"/kaggle/input/**/runs/all_{arch}_s*/model.pt", recursive=True)):
        found.setdefault(arch, {}).setdefault(Path(p).parent.name, Path(p).parent)  # each seed once
    if arch in found:
        break
if not found:
    raise SystemExit("no plain 71-statement runs attached")
arch, by_name = next(iter(found.items()))
runs = sorted(by_name.values())
print("models:", [r.name for r in runs], flush=True)
datasets = {k: v for k, v in {
    "georgia_us": first_dir("Georgia"),
    "cpsc2018_china": first_dir("Training_WFDB") or first_dir("cpsc_2018"),  # Kaggle: physionet/china-physiological-signal-challenge-in-2018
    "chapman_shaoxing_china": first_dir("WFDB_ShaoxingUniv"),
    "ningbo_china": first_dir("WFDB_Ningbo"),
}.items() if v is not None}
print("datasets:", {k: str(v) for k, v in datasets.items()}, flush=True)
report = sorted(glob.glob(f"/kaggle/input/**/ptbxl_all_{arch}_ens*.json", recursive=True))
if not report:  # without it the calibration is missing: refuse rather than report uncalibrated numbers by accident
    raise SystemExit(f"no evaluation report for {arch}; attach the evaluation job's output")
run_external(runs, datasets, Path(report[0]), f"/kaggle/working/results/external_{arch}")
