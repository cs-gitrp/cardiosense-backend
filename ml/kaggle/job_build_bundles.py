"""Kaggle CPU notebook: build the served model bundles from the trained runs, through the serving path."""
# %% [markdown]
# # Build the served CardioSense model bundles
#
# Three bundles, each measured exactly the way the API reads an upload (`ml/cardiosense_ml/build_bundles.py`):
#
# | Bundle | Models | Reads |
# | --- | --- | --- |
# | `ptbxl71-combined-v1` | ECGFounder + resnet1d_wang x5 (best combination on fold 9) | full 12-lead, at least 10 s |
# | `ptbxl71-light-v1` | resnet1d_wang x5 | full 12-lead, 2.5 s and up (browser-sized) |
# | `ptbxl71-partial-v1` | lead-presence-aware resnet1d_wang x2 | printouts and missing leads |
#
# Every PTB-XL fold 9 and fold 10 record is read at 500 Hz, each model's input is built by `serving.py`
# (ECGFounder's own filters; the others raw, as trained), and the exported ONNX file produces the logits.
# Fold 9 fits the per-model temperatures, cut-offs and conformal calls; fold 10 only reports.

# %% Setup
import glob
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxscript", "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = "/kaggle/working/bundles"

# %% Verify inputs
db = glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
assert db, "PTB-XL is not attached"
PTBXL_ROOT = os.path.dirname(db[0])
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())
print("PTB-XL    :", PTBXL_ROOT)
for pat in ("all_ecgfounder_s*", "all_resnet1d_wang_s[0-9]", "all_resnet1d_wang_masked_s*"):
    print(f"{pat:<30}", sorted({os.path.basename(os.path.dirname(p)) for p in
                                glob.glob(f"/kaggle/input/**/runs/{pat}/model.pt", recursive=True)}))

# %% Export, measure through the serving path, build the bundles (about an hour; progress below)
from cardiosense_ml.build_bundles import run  # noqa: E402

report = run(PTBXL_ROOT, "/kaggle/input", OUT, workers=os.cpu_count() or 4)

# %% [markdown]
# ## Results (PTB-XL fold 10, inputs built by the serving path)

# %% Headline numbers
import pandas as pd  # noqa: E402

rows = []
for name, b in report["bundles"].items():
    t = b["test"]
    rows.append({"bundle": name, "macro AUC": round(t["macro_auc"], 4),
                 "95% CI": f"{t['macro_auc_ci95']['low']:.4f}-{t['macro_auc_ci95']['high']:.4f}",
                 "ECE": round(t["ece"], 4), "single models": t["single_model_macro_auc"],
                 "gain over best single": t["combination_gain"]})
display(pd.DataFrame(rows))  # noqa: F821
print("light model served raw vs with a 0.5 Hz high-pass:", report["highpass_effect_resnet"])
print("ONNX vs PyTorch:", report["parity"])

# %% Partial-lead model by scenario
print(json.dumps({k: v["macro_auc"] for k, v in
                  (report["bundles"]["ptbxl71-partial-v1"]["test"]["by_scenario"] or {}).items()}, indent=1))

# %% Files to ship
for p in sorted(glob.glob(f"{OUT}/ptbxl71-*/*")):
    print(f"{os.path.getsize(p) / 1e6:8.1f} MB  {p}")
