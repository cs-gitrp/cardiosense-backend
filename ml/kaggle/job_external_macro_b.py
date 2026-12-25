"""Kaggle CPU notebook: external validation of the served bundles on Ningbo and SPH Shandong again, keeping each record's answers."""
# %% [markdown]
# # External validation, part 2: Ningbo and Shandong (SPH)
#
# Same protocol as the first external run (`external_served.py`): each record is read exactly as an upload,
# routed to the bundle that can read it, no retraining. 3000 records per dataset (fixed random sample).
#
# - **Ningbo First Hospital** (China; CinC 2021 format, SNOMED labels; Kaggle copy, CC BY 4.0).
# - **SPH, Shandong Provincial Hospital** (China; Figshare collection 5779802, CC0; AHA statement codes mapped to
#   PTB-XL statements only where the meaning is the same: `AHA_TO_PTBXL`).

# %% Setup
import glob
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime", "wfdb", "h5py"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = "/kaggle/working/results"
BUNDLES = [str(Path(glob.glob(f"/kaggle/input/**/{b}/bundle.json", recursive=True)[0]).parent)
           for b in ("ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1")]
NINGBO = sorted(glob.glob("/kaggle/input/**/WFDB_Ningbo", recursive=True))
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| bundles", BUNDLES)
print("Ningbo:", NINGBO)
assert NINGBO, "Ningbo dataset not attached"

# %% SPH: metadata, then a fixed random 3000-record sample streamed out of the 2.2 GB archive
SPH = Path("/kaggle/working/sph")
SPH.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve("https://ndownloader.figshare.com/files/34793152", SPH / "metadata.csv")
meta = pd.read_csv(SPH / "metadata.csv")
keep = set(meta["ECG_ID"].sample(3000, random_state=0))
n = 0
with urllib.request.urlopen("https://ndownloader.figshare.com/files/32630684") as r, tarfile.open(fileobj=r, mode="r|") as t:
    for m in t:  # an uncompressed tar despite the .tar.gz name
        stem = Path(m.name).stem
        if m.isfile() and stem in keep:
            (SPH / f"{stem}.h5").write_bytes(t.extractfile(m).read())
            n += 1
print("SPH records extracted:", n)

# %% Keep every record's answers (the published run kept only the summaries)
# The scoring code is called unchanged. This wraps its summary step to also save, for each record read: its labels, the
# probabilities for the mapped statements and whether the product answered. From those, one interval for a hospital's
# average can be measured by resampling whole ECGs, which the per-statement intervals cannot give.
import json  # noqa: E402
from cardiosense_ml import external_served as ES  # noqa: E402

KEPT, _summary = Path("/kaggle/working/records"), ES._summarise
KEPT.mkdir(parents=True, exist_ok=True)


def keep(name, heas, res, codes, col, *rest):
    ok = [r for r in res if "p" in r]
    np.savez_compressed(KEPT / f"{name}.npz", record=np.array([r["record"] for r in ok]), codes=np.array(codes),
                        y=np.array([r["y"] for r in ok], np.int8), p=np.stack([r["p"] for r in ok])[:, col],
                        answered=np.array([r["status"] != "refused" for r in ok]))
    return _summary(name, heas, res, codes, col, *rest)


ES._summarise = keep

# %% Run both
from cardiosense_ml.external_served import run, run_sph  # noqa: E402

nb = run(BUNDLES, {"ningbo_china": Path(NINGBO[0])}, OUT, per_dataset=3000, workers=os.cpu_count() or 4)
sph = run_sph(BUNDLES, SPH, SPH / "metadata.csv", OUT, workers=os.cpu_count() or 4)

REPORTS = [nb, sph]

# % Does this repeat give the published numbers?
PUBLISHED = {"ningbo_china": 0.912787144764513, "sph_shandong_china": 0.9497125977772133}
for rep in REPORTS:
    for name, d in rep["datasets"].items():
        print(f"{name}: macro {d['macro_auc_answered']:.4f} (published {PUBLISHED[name]:.4f}), answered {d['answered']:.4f}, "
              f"saved {len(np.load(KEPT / (name + '.npz'))['y'])} records")

# %% [markdown]
# ## Results

# %% Per dataset and per statement
for rep in (nb, sph):
    for name, d in rep["datasets"].items():
        print(name, {k: d.get(k) for k in ("n_read", "answered", "macro_auc_answered", "macro_auc_all_records",
                                            "wrong_likely_per_record_mapped", "missed_per_record_mapped")})
        display(pd.Series({s: v["auc_answered"] for s, v in d.get("statements", {}).items()}).round(3))  # noqa: F821
