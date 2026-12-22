"""Kaggle GPU job (T4 x2, internet on): digitise the camera coach's pictures with the pinned Open-ECG-Digitizer
(345f44e, served settings; cardiosense_ml/vision/coach/labels.py). Scoring is a separate CPU job
(job_coach_score.py): the GPU only digitises.

PART (set per launch):
- "real": ECG-Image-Database D0/D1/D2 (CC BY-ND 4.0, read only, nothing of it leaves in the output but the digitised
  signals and the small model inputs, which stay private) and PM-ECG-ID's real captures (GPL-3.0-or-later, evaluation
  only), downloaded from Zenodo.
- "synth": the drawn pictures of job_coach_render.py (both shards attached as kernel sources).
Output /kaggle/working/labels_<part>: sig_*.npz (int16 microvolts), info_*.jsonl, items.jsonl; for "real" also
inputs_frame.npy / inputs_detail.npy / keys.json and preview/*.jpg (every fourth ECG at 1600 px, for checking the browser's own
  classical checks on real pictures; private).
A job stopped by its time budget is finished by a rerun with its own output attached.
"""
# %% Setup
import glob
import json
import os
import shutil
import sys
import time
import zlib

PART = "real"
BUDGET_H = 9.0

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
import numpy as np  # noqa: E402

from cardiosense_ml.vision import bench  # noqa: E402
from cardiosense_ml.vision.coach import dataset, layouts, worker  # noqa: E402

SMOKE = bool(os.environ.get("COACH_SMOKE"))
OUT = f"/kaggle/working/labels_{PART}"
os.makedirs(OUT, exist_ok=True)
for p in glob.glob(f"/kaggle/input/**/labels_{PART}/*_*_*.*", recursive=True):  # an earlier run's results
    shutil.copy(p, OUT)
TOOL = worker.setup_tool()

# %% The pictures
if PART == "real":
    base = bench.database_root()
    got = glob.glob("/kaggle/input/**/pm/data/metadata.csv", recursive=True)  # job_coach_pm.py's output
    pm = os.path.dirname(os.path.dirname(got[0])) if got else dataset.fetch_pm("/tmp/pm")
    items = dataset.d01_items(base) + dataset.d2_items(base) + dataset.pm_items(pm)
else:
    items = []
    for ix in sorted(glob.glob("/kaggle/input/**/renders_*/index.jsonl", recursive=True)):
        folder = os.path.join(os.path.dirname(ix), "frames")
        for ln in open(ix):
            r = json.loads(ln)
            if r["role"] != "label":
                continue
            lay = layouts.LAYOUTS[r["layout_name"]]
            items.append({"key": r["key"], "source": "renders", "capture": "render", "record": r["record"],
                          "split": r["split"], "family": lay.family, "layout_name": r["layout_name"],
                          "path": f"{folder}/{r['key']}.jpg", "n": 5000, "fs": 1000 if lay.family == "6x1" else 500,
                          "leads": list(lay.leads)})
# val and test first, then train: a budget stop then costs training pictures only. Shuffled with a fixed seed, so a
# partly labelled training set is still a random one.
rng = np.random.default_rng(dataset.SEED)
items = [items[i] for i in rng.permutation(len(items))]
items.sort(key=lambda it: it["split"] == "train")
if SMOKE:
    items = items[::max(1, len(items) // 60)]
from collections import Counter  # noqa: E402

print(len(items), Counter((i["source"], i["split"]) for i in items), flush=True)
with open(f"{OUT}/items.jsonl", "w") as f:
    f.writelines(json.dumps(i) + "\n" for i in items)

# %% The model's inputs of the real pictures (the drawn ones already have theirs)
if PART == "real":
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from cardiosense_ml.vision.coach import frames

    os.makedirs(f"{OUT}/preview", exist_ok=True)

    def small(it):
        rgb = worker._read(it["path"], None)
        h, w = rgb.shape[:2]
        if it["split"] != "train" and zlib.crc32(it["record"].encode()) % 4 == 0:
            s = 1600 / max(h, w)
            pv = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            cv2.imwrite(f"{OUT}/preview/{it['key']}.jpg", pv[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        return frames.frame_input(rgb), frames.detail_input(rgb)

    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(small, items))
    np.save(f"{OUT}/inputs_frame.npy", np.stack([g[0] for g in got]))
    np.save(f"{OUT}/inputs_detail.npy", np.stack([g[1] for g in got]))
    json.dump([i["key"] for i in items], open(f"{OUT}/keys.json", "w"))
    del got
    # the truths of PM-ECG-ID travel with the labels, so that scoring needs no second download
    truth = dataset.pm_truth(pm, [i for i in items if i["source"] == "PM"])
    np.savez_compressed(f"{OUT}/pm_truth.npz", **{k: worker.to_int16(v) for k, v in truth.items()})
print("inputs ready", round((time.time() - T0) / 60, 1), "min", flush=True)

# %% Digitise
res = worker.run(items, TOOL, OUT, per_gpu=1, budget_s=BUDGET_H * 3600 - (time.time() - T0))
miss = [i["key"] for i in items if i["key"] not in res]
print(len(res), "digitised,", len(miss), "left;", round((time.time() - T0) / 60, 1), "min")
print("tool errors", Counter(v["error"][:60] for v in res.values() if v.get("error")).most_common(8))
json.dump({"part": PART, "done": len(res), "left": len(miss), "minutes": round((time.time() - T0) / 60, 1)},
          open(f"{OUT}/run.json", "w"))
