"""Kaggle CPU notebook: every PTB-XL record's median beat and measurements for the normal twin (twin/build.py)."""
# %% [markdown]
# # Normal twin: median beats of all PTB-XL records, and what the product says about the normal ones
#
# Rules fixed before this ran: the docstring of `cardiosense_ml/twin/build.py` (19 Dec 2026). This job only measures;
# the library, its calibration (fold 9) and its validation (fold 10) are built from its output.

# %% Setup
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnx", "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = Path("/kaggle/working/twin")
REG = Path("/kaggle/working/registry")
LIMIT = int(os.environ.get("TWIN_LIMIT", "0")) or None
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())
PTBXL = Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent

from cardiosense_ml.evidence import extract as E  # noqa: E402
from cardiosense_ml.twin import build as B  # noqa: E402

# %% Try the whole job on a few records first, so that a mistake shows in a minute and not in an hour
t0 = time.time()
print(json.dumps(B.extract(PTBXL, Path("/kaggle/working/try"), workers=os.cpu_count() or 4, limit=8), indent=1))


# %% The five served bundles, every model file checked against its bundle.json
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


BUNDLES = {}
for name in E.SERVED_ORDER:
    src = next(Path(p) for p in sorted(glob.glob(f"/kaggle/input/**/{name}/bundle.json", recursive=True))
               if "evidence-registry" in p)
    d = REG / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, d / "bundle.json")
    for m in json.loads(src.read_text())["models"]:
        good = next((p for p in glob.glob(f"/kaggle/input/**/{m['file']}", recursive=True) if sha(p) == m["sha256"]), None)
        assert good is not None, f"no file matching {name}/{m['file']}"
        if not (d / m["file"]).exists():
            os.symlink(good, d / m["file"])
    BUNDLES[name] = str(d)
print(B.serve_candidates(PTBXL, BUNDLES, "/kaggle/working/try", workers=os.cpu_count() or 4, limit=16))
shutil.rmtree("/kaggle/working/try")

# %% Beats and measurements, all folds
print(json.dumps(B.extract(PTBXL, OUT, workers=os.cpu_count() or 4, limit=LIMIT), indent=1), flush=True)

# %% The served reading of every folds 1-8 record that meets the library's label rule
t0 = time.time()
print(B.serve_candidates(PTBXL, BUNDLES, OUT, workers=os.cpu_count() or 4, limit=LIMIT), f"{time.time() - t0:.0f} s")
shutil.rmtree(REG)
for p in sorted(OUT.rglob("*")):
    print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.name}")
