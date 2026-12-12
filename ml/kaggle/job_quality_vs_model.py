"""Kaggle CPU job: calibrate the quality gate against real model harm (pilot superdiagnostic models, fold 10)."""
import glob
import os
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.quality_calibrate import run  # noqa: E402

# plain 100 Hz scratch models only (ECGFounder reads 500 Hz, masked models are a different model), each run once
found = {}
# a dataset's folders may or may not keep a "runs/" prefix on Kaggle, so search for the run folders themselves
for p in sorted(glob.glob("/kaggle/input/**/superdiagnostic_*_s0/model.pt", recursive=True)):
    d = Path(p).parent
    if "ecgfounder" not in d.name and "masked" not in d.name:
        found.setdefault(d.name, d)
runs = list(found.values())
if not runs:
    raise SystemExit("no pilot model runs attached (expected superdiagnostic_<arch>_s0/model.pt)")
print("models:", [r.name for r in runs], flush=True)
# second arm: does removing baseline wander before the model undo its harm, and what does it cost when clean?
run(runs, "/kaggle/working/results", workers=os.cpu_count() or 4, name="quality_gate_vs_model_highpass", with_highpass=True)
