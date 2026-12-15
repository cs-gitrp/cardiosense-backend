"""Kaggle CPU notebook: do the wander-trained light models replace the served ones? (wander_eval.py)"""
# %% [markdown]
# # Route to the wander-trained models only when wander is present
#
# The wander-trained light models are far more robust to baseline wander but cost 0.006 AUC on clean ECGs, so they
# failed their own rule. Here a wander score (largest slow, < 0.5 Hz, swing in any lead, mV) routes each reading:
# above tau -> wander-trained models, otherwise the served ones. **tau is chosen on fold 9** (smallest value keeping
# clean AUC within 0.001 of the served models). **Rule, fixed before the result**, on fold 10: adopt if clean routed AUC
# is not worse than served by more than 0.002 (paired bootstrap) and the wander harm at 1 mV and 2 mV at least halves.

# %% Setup and inputs
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
PTBXL = os.path.dirname(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0])
print("PTB-XL:", PTBXL, "| CPU cores", os.cpu_count())
print(sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/runs/all_resnet1d_wang_s*/model.pt", recursive=True)}))

# %% Evaluate
from cardiosense_ml.wander_eval import run_routing  # noqa: E402

report = run_routing(PTBXL, "/kaggle/input", "/kaggle/working/results", workers=os.cpu_count() or 4)

# %% Verdict
import pandas as pd  # noqa: E402

display(pd.DataFrame({k: report["fold10"][k] for k in ("served", "routed", "routed_share")},  # noqa: F821
                     index=[f"{l} mV" for l in report["levels_mV"]]).round(4))
print("tau (mV):", report["tau_mV"], "| clean difference:", report["clean_difference"])
print("rule:", report["rule"], "\nADOPT:", report["adopt"])
