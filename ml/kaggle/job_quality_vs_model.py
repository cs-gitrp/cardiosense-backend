"""Kaggle CPU job: calibrate the quality gate against real model harm (pilot superdiagnostic models, fold 10)."""
import glob
import os
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.quality_calibrate import run  # noqa: E402

runs = sorted(Path(p).parent for p in glob.glob("/kaggle/input/**/runs/superdiagnostic_*_s0/model.pt", recursive=True))
print("models:", [r.name for r in runs], flush=True)
run(runs, "/kaggle/working/results", workers=os.cpu_count() or 4)
