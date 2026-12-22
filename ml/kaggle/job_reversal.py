"""Kaggle CPU notebook: validate the limb-electrode reversal checks on PTB-XL (see reversal_eval.py)."""
# %% [markdown]
# # Limb-electrode reversal checks: validation on PTB-XL
#
# Swapped limb electrodes silently change what a model reads (a normal ECG swapped left/right arm reads as
# ST/T change + MI). CardioSense checks two swaps from the median beat (chest leads are unchanged by any limb swap):
#
# - **left/right arm**: lead I inverted (negative P wave and QRS)
# - **right arm/left leg**: lead II inverted (negative P wave and QRS)
#
# **Protocol.** 1000 records from training folds 1-8 choose the P-wave threshold (and whether to also require a
# positive aVR) that catches the most simulated swaps in sinus rhythm with at most 0.5% false alarms. Fold 10 is
# then scored once. Catches are reported on sinus rhythm only (no P waves in atrial fibrillation).
#
# **Which pair is named** (22 Dec 2026). The reading now names the two electrodes so a page can draw them, and a
# diagram naming the wrong pair is worse than none. The two signatures are not exclusive: after a right arm / left leg
# swap, lead I shows lead III upside down, which can look like swapped arms. Each simulated swap is therefore counted
# as named `right`, `ambiguous` (both fired), `wrong` (only the other) or `missed`, with a 95% upper bound on `wrong`.
# A candidate tie-break for the ambiguous case - the kind whose own lead has the more negative P wave - is scored but
# is NOT used in the product unless it is right in at least 90% of ambiguous training cases. All of this is fixed in
# the `reversal_eval.py` docstring before this run.

# %% Setup
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = "/kaggle/working/results"

# %% Verify inputs
db = glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
assert db, "PTB-XL is not attached"
print("code bundle :", CODE, "| build", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip())
print("PTB-XL      :", os.path.dirname(db[0]))
print("CPU cores   :", os.cpu_count())

# %% Run the validation (about 3,200 records x 4 versions; progress below)
from cardiosense_ml.reversal_eval import run  # noqa: E402

t0 = time.time()
rep = run(OUT, workers=os.cpu_count() or 4)
print(f"done in {(time.time() - t0) / 60:.1f} min")

# %% [markdown]
# ## Results

# %% Chosen rule and fold-10 numbers
import pandas as pd  # noqa: E402

print("chosen on folds 1-8:", rep["chosen"])
display(pd.DataFrame([rep["test"]], index=["fold 10"]).T)  # noqa: F821 (notebook builtin)
display(pd.DataFrame(rep["test_by_group"]).T)  # noqa: F821

# %% Which pair gets named, for each simulated swap (fold 10, sinus rhythm)
naming = pd.DataFrame({k: rep["test"][f"naming_{k}"] for k in ("LA-RA", "RA-LL")}).T
display(naming[["right", "ambiguous", "wrong", "missed", "n", "wrong_upper95", "tie_break_right", "tie_break_n"]])  # noqa: F821
print("training folds, for the pre-registered tie-break decision:")
tr = [s for s in rep["train_sweep"] if (s["p_mv"], s["require_avr"]) == (rep["chosen"]["p_mv"], rep["chosen"]["require_avr"])]
display(pd.DataFrame({k: tr[0][f"naming_{k}"] for k in ("LA-RA", "RA-LL")}).T)  # noqa: F821

# %% Training-fold sweep (how the threshold was chosen)
sweep = pd.DataFrame(rep["train_sweep"])
display(sweep[["p_mv", "require_avr", "false_alarms", "caught_LA-RA", "caught_RA-LL", "flagged_LA-LL"]])  # noqa: F821

# %% Records flagged on fold 10 (real recordings, correct electrodes as far as anyone knows)
print(json.dumps(rep["test_flagged_scp_codes"], indent=1)[:3000])
