"""Kaggle CPU notebook: do the wander-trained light models replace the served ones? (wander_eval.py)"""
# %% [markdown]
# # Wander-trained light models vs the served ones (PTB-XL fold 10)
#
# Both 5-seed ensembles read the test fold through the serving path, clean and with held-out baseline wander
# (one 0.15-0.4 Hz sinusoid in all leads at 0.5-4 mV; a form training never used).
# **Rule, fixed before the result:** adopt the wander-trained models only if clean macro AUC is not worse by more than
# 0.002 (paired bootstrap) **and** their AUC drop at 1 mV and 2 mV of wander is at most half the served models'.

# %% Setup and inputs
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
PTBXL = os.path.dirname(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0])
print("PTB-XL:", PTBXL, "| CPU cores", os.cpu_count())
print(sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/runs/all_resnet1d_wang_s*/model.pt", recursive=True)}))

# %% Evaluate
from cardiosense_ml.wander_eval import run  # noqa: E402

report = run(PTBXL, "/kaggle/input", "/kaggle/working/results", workers=os.cpu_count() or 4)

# %% Verdict
import pandas as pd  # noqa: E402

display(pd.DataFrame(report["macro_auc"], index=[f"{l} mV" for l in report["levels_mV"]]).round(4))  # noqa: F821
print("clean difference:", report["clean"], "\nrule:", report["rule"], "\nADOPT:", report["adopt"])
