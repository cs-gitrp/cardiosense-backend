"""Kaggle CPU job (internet on): Paper 1 pilot, digitisation doubt by test-time augmentation (vision/tta.py, rules
fixed 16 Dec 2026). Open-ECG-Digitizer, seed 42, on the original and 3 augmented copies of every D0 fold-10 and
fold-9 image of variants 04 and 06; one of tta.SHARDS shards (every SHARDS-th image).

Launch one job per shard: copy this file with SHARD set (0..4) and pass it to ml/tools/kaggle_run.sh.
Output /kaggle/working/digit: signals/*.npz (key = <image key>_t<copy>), metrics.jsonl, run_*.json.
A shard stopped by the time budget is finished by a rerun over its missing keys.
"""
import glob
import os
import sys
import time

SHARD = 0  # set per launch

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import bench, tta  # noqa: E402

base = bench.database_root()
items = tta.items(base, "/kaggle/working/aug", SHARD)
print(f"shard {SHARD}: {len(items)} images ({len(items) // tta.COPIES} originals x {tta.COPIES})", flush=True)

# %%
log = bench.run(base, "open-ecg-digitizer", items, (42,), "/kaggle/working/digit", group=f"tta{SHARD}",
                budget_s=11 * 3600, chunk=12, t_start=T0)
print("stopped by budget" if log.get("stopped_by_budget") else "all done", round(log["seconds"] / 3600, 2), "h")

# %%
import shutil  # noqa: E402

shutil.rmtree("/kaggle/working/aug", ignore_errors=True)  # rebuilt deterministically from the database when needed
