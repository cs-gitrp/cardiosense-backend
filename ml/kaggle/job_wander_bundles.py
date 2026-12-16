"""Kaggle CPU notebook: the wander-routed bundles for the product, measured through the serving path."""
# %% [markdown]
# # Baseline-wander routing in the served product
#
# On 15 Dec routing was adopted for the light model: ECGs whose wander score is above 0.3974 mV are read by the
# wander-trained resnet1d_wang x5. This notebook builds what the product needs, every number measured exactly the way
# the API reads an upload (`ml/cardiosense_ml/wander_bundles.py`), on PTB-XL fold 9 (choices) and fold 10 (reports),
# clean and with 0.5 / 1 / 2 / 4 mV of added wander.
#
# **Rules, written before any of these numbers:**
#
# * **A. Light**: the routed light model must reproduce the 15 Dec result within 0.002 AUC at every wander level
#   through ONNX and the serving path, or nothing ships.
# * **B. Combined** (ECGFounder + wander-trained x5, a new candidate): not needed if the served combined model loses
#   under 0.01 AUC at 2 mV; otherwise tau is the smallest fold-9 clean quantile keeping clean AUC within 0.001, and it
#   is adopted only if on fold 10 clean AUC is not worse by more than 0.002 (paired bootstrap) and the wander harm at
#   1 and 2 mV at least halves.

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
for pat in ("all_ecgfounder_s*", "all_resnet1d_wang_s[0-9]", "all_resnet1d_wang_s[0-9]_wander"):
    print(f"{pat:<34}", sorted({os.path.basename(os.path.dirname(p)) for p in
                                glob.glob(f"/kaggle/input/**/runs/{pat}/model.pt", recursive=True)}))

# %% Export, measure every record at every wander level, decide by the rules, build the bundles (about an hour)
from cardiosense_ml.wander_bundles import run  # noqa: E402

report = run(PTBXL_ROOT, "/kaggle/input", OUT, workers=os.cpu_count() or 4)

# %% [markdown]
# ## Results (PTB-XL fold 10)

# %% Light model: served vs routed, against 15 Dec
import pandas as pd  # noqa: E402

lv = [f"{l} mV" for l in report["levels_mV"]]
display(pd.DataFrame({k: report["light"][k] for k in ("served", "routed", "routed_share")}, index=lv).round(4))  # noqa: F821
print("max gap vs 15 Dec:", round(report["light"]["max_gap_vs_15_dec"], 5), "| reproduced:", report["light"]["reproduced"])

# %% Combined model: the rule
c = report["combined"]
print(json.dumps({k: c.get(k) for k in ("needed", "reason", "tau_mV", "clean_difference", "rule", "adopt")}, indent=1))
cols = {"served": c["served_fold10"], **({"routed": c["routed_fold10"], "routed_share": c["routed_share_fold10"]}
                                          if c.get("needed") else {})}
display(pd.DataFrame(cols, index=lv).round(4))  # noqa: F821

# %% Wrong "likely" calls per ECG under wander (default fit: miss 0.1, wrong-likely 0.005)
for name, rows in report["calls_under_wander"].items():
    display(pd.DataFrame({k: [r["wrong_likely_per_record"] for r in v] for k, v in rows.items()},  # noqa: F821
                         index=lv).round(3).rename_axis(name))

# %% Files to ship
print("built:", list(report["built"]))
for p in sorted(glob.glob(f"{OUT}/ptbxl71-*/*")):
    print(f"{os.path.getsize(p) / 1e6:8.1f} MB  {p}")
