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
# only reported. Data: PhysioNet (`mitdb` 1.0.0, `incartdb` 1.0.0, ODC-By), downloaded here.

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

# %% Data from PhysioNet
import wfdb

DATA = "/kaggle/temp/physionet"
os.makedirs(DATA, exist_ok=True)
t0 = time.time()
wfdb.dl_database("mitdb", os.path.join(DATA, "mitdb"))
print(f"mitdb in {time.time() - t0:.0f} s:", len(glob.glob(f"{DATA}/mitdb/*.hea")), "headers")
incart = os.path.join(DATA, "incartdb")
try:
    t0 = time.time()
    wfdb.dl_database("incartdb", incart)
    print(f"incartdb in {time.time() - t0:.0f} s:", len(glob.glob(f"{incart}/*.hea")), "headers")
except Exception as e:  # INCART is an extra test: the job reports without it rather than fail
    print("INCART download failed:", repr(e))
    incart = None

# %% Train, test, build the bundle
import torch

from cardiosense_ml.beats_train import run

device = "cuda" if torch.cuda.is_available() else "cpu"
report = run(os.path.join(DATA, "mitdb"), "/kaggle/working", incart, epochs=30, device=device,
             created=time.strftime("%Y-%m-%d"), log=lambda s: print(s, flush=True))

# %% Summary
for variant, v in report["variants"].items():
    for name, t in v["test"].items():
        c = t["classes"]
        f = lambda x: "n/a" if x is None else f"{100 * x:.1f}"
        print(f"{variant:5} {name:32} S Se {f(c['S']['se'])} +P {f(c['S']['ppv'])} | "
              f"V Se {f(c['V']['se'])} +P {f(c['V']['ppv'])} | beats {t['beats']}")
