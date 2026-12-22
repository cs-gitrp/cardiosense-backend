"""Kaggle CPU job: the camera coach's drawn pictures (cardiosense_ml/vision/coach: page.py, camera.py, dataset.py).

PTB-XL 1.0.3 (CC BY 4.0) records -> pages -> camera frames, as fixed in the pre-registration
(job_coach_train.py). One of SHARDS shards (Kaggle keeps at most 20 GB per job): launch one copy per shard with SHARD
set. Output /kaggle/working/renders_<shard>: frames/*.jpg (only pictures the digitiser will label, quality 95),
inputs_<shard>.npz (the model's 320 px frame and detail patches of every picture) and index_<shard>.jsonl (layout,
corners, turn, every damage amount).
"""
# %% Setup
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

SHARD, SHARDS = 0, 2

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cardiosense_ml.data.ptbxl import PTBXL  # noqa: E402
from cardiosense_ml.vision import bench  # noqa: E402
from cardiosense_ml.vision.coach import dataset, render  # noqa: E402

cv2.setNumThreads(1)
db = PTBXL.load("/kaggle/input")
held = {int(r[3:]) for r in bench.PTBXL_FOLDS} | dataset.pm_record_ids()
records = dataset.synth_records(db.meta, held)
print({k: len(v) for k, v in records.items()}, "records;", db.root, flush=True)
plan = dataset.synth_plan(records)
for it in plan:
    it["signal"] = None if it["record"] < 0 else str(db.root / db.meta.loc[it["record"], "filename_hr"])
plan = plan[SHARD::SHARDS]
if os.environ.get("COACH_SMOKE"):
    plan = plan[:200]
OUT = f"/kaggle/working/renders_{SHARD}"
os.makedirs(f"{OUT}/frames", exist_ok=True)
print(len(plan), "pictures,", os.cpu_count(), "CPUs", flush=True)

# %% Draw
index, frames, details = [], np.zeros((len(plan), 320, 320, 3), np.uint8), np.zeros((len(plan), 192, 288), np.uint8)
with ProcessPoolExecutor(os.cpu_count()) as ex:
    for k, (row, f, d) in enumerate(ex.map(render.one, plan, [f"{OUT}/frames"] * len(plan), chunksize=8)):
        index.append(row)
        frames[k], details[k] = f, d
        if k % 500 == 0:
            print(k, round(time.time() - T0), "s", flush=True)
np.save(f"{OUT}/inputs_frame.npy", frames)
np.save(f"{OUT}/inputs_detail.npy", details)
with open(f"{OUT}/index.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in index)
size = sum(os.path.getsize(p) for p in glob.glob(f"{OUT}/**/*", recursive=True)) / 1e9
print("done", round((time.time() - T0) / 60), "min,", round(size, 2), "GB")
