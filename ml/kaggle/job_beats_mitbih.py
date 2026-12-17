"""Kaggle CPU notebook: the single-lead beat classifier (normal / atrial extra / ventricular extra) for watch strips."""
# %% [markdown]
# # Beat classifier for watch ECGs, by the AAMI inter-patient protocol
#
# Trains `cardiosense_ml.beats` on MIT-BIH Arrhythmia DS1 and tests on DS2 (de Chazal 2004 split, paced records
# 102, 104, 107, 217 left out), plus INCART leads I and II as an external test. Everything is in
# `ml/cardiosense_ml/beats_train.py`; the protocol is in its docstring.
#
# **Rules, written before any of these numbers:** the served variant is "both" (every MIT-BIH lead as a single-lead
# example) whatever the test says; decision offsets come from DS1 out-of-fold predictions only; DS2 and INCART are
# only reported. Data: PhysioNet `mitdb` 1.0.0 and `incartdb` 1.0.0 (ODC-By), from Kaggle mirrors of PhysioNet's zips,
# each file checked against PhysioNet's SHA256SUMS.txt.

# %% Setup
import glob
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb", "neurokit2", "onnx", "onnxscript",
                "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())

# %% Data: PhysioNet's own zips (Kaggle mirrors), checked against PhysioNet's SHA256SUMS.txt
import hashlib

import wfdb


def find_db(marker):
    hits = [h for h in glob.glob(f"/kaggle/input/**/{marker}", recursive=True) if ".old-headers" not in h]
    return os.path.dirname(sorted(hits)[0]) if hits else None


def verify(folder, stems):
    """Every file of the records used must match PhysioNet's SHA256SUMS.txt (shipped inside its zip)."""
    sums = os.path.join(folder, "SHA256SUMS.txt")
    if not os.path.exists(sums):
        raise SystemExit(f"{folder}: no SHA256SUMS.txt, cannot check the mirror")
    want = dict(reversed(line.split(maxsplit=1)) for line in open(sums) if line.strip())
    want = {k.strip(): v for k, v in want.items()}
    bad = checked = 0
    for stem in stems:
        for ext in (".hea", ".dat", ".atr"):
            name = stem + ext
            if name in want:
                h = hashlib.sha256(open(os.path.join(folder, name), "rb").read()).hexdigest()
                bad += h != want[name]
                checked += 1
    if bad or checked < 2 * len(stems):
        raise SystemExit(f"{folder}: {bad} of {checked} files differ from PhysioNet's checksums (or too few listed)")
    print(folder, "matches PhysioNet's SHA256SUMS for", len(stems), "records")


DATA = "/kaggle/temp/physionet"
mitdb = find_db("100.hea")
if mitdb is None:  # no mirror attached: PhysioNet directly
    mitdb = os.path.join(DATA, "mitdb")
    wfdb.dl_database("mitdb", mitdb)
from cardiosense_ml.beats_train import DS1, DS2

verify(mitdb, [str(r) for r in DS1 + DS2])
incart = find_db("I01.atr")
if incart is not None:
    verify(incart, [f"I{i:02d}" for i in range(1, 76)])
else:
    print("INCART not attached: reported without it")
print("mitdb:", mitdb, "| incart:", incart)

# %% Train, test, build the bundle
import torch

from cardiosense_ml.beats_train import run

device = "cuda" if torch.cuda.is_available() else "cpu"
report = run(mitdb, "/kaggle/working", incart, epochs=30, device=device,
             created=time.strftime("%Y-%m-%d"), log=lambda s: print(s, flush=True))

# %% Summary
for variant, v in report["variants"].items():
    for name, t in v["test"].items():
        c = t["classes"]
        f = lambda x: "n/a" if x is None else f"{100 * x:.1f}"
        print(f"{variant:5} {name:32} S Se {f(c['S']['se'])} +P {f(c['S']['ppv'])} | "
              f"V Se {f(c['V']['se'])} +P {f(c['V']['ppv'])} | beats {t['beats']}")
