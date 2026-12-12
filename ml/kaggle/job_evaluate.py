"""Kaggle CPU job: evaluate finished training runs (ensembles, calibration, CIs, subgroups, figures).

Attach the training job(s) as kernel sources and the prepared cache. GPU sessions do not wait for this step.
"""
import glob
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.evaluate import evaluate  # noqa: E402

out = Path("/kaggle/working/results")
for summary in glob.glob("/kaggle/input/**/results/runs/*/summary.json", recursive=True):
    d = Path(summary).parent
    if not (out / "runs" / d.name).exists():
        shutil.copytree(d, out / "runs" / d.name, ignore=shutil.ignore_patterns("model.pt"))
meta = glob.glob("/kaggle/input/**/ptbxl/meta.csv", recursive=True)[0]
print("runs:", sorted(p.name for p in (out / "runs").iterdir()), flush=True)
evaluate(out / "runs", meta, out, n_boot=1000)
