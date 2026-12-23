"""Kaggle CPU job: score the camera coach's digitised pictures against the true signals (Challenge 2024 SNR per lead,
printed samples only; cardiosense_ml/vision/coach/labels.score). Attach job_coach_label.py's outputs as kernel
sources (both parts), plus PTB-XL 1.0.3 and ECG-Image-Database. Output /kaggle/working/labels.jsonl: one line per
picture (snr per lead, recovered, page_snr, the tool's layout)."""
# %%
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
import numpy as np  # noqa: E402

from cardiosense_ml.data.ptbxl import PTBXL  # noqa: E402
from cardiosense_ml.vision import bench  # noqa: E402
from cardiosense_ml.vision.coach import dataset, labels, layouts, worker  # noqa: E402

db = PTBXL.load("/kaggle/input")
BASE = bench.database_root()
PM = {}
for p in glob.glob("/kaggle/input/**/pm_truth.npz", recursive=True):
    z = np.load(p)
    PM.update({k: worker.from_int16(z[k]).astype(np.float64) for k in z.files})


def truth(it):
    if it["source"] != "renders":
        return dataset.truth_and_mask(it, BASE, PM)
    lay = layouts.LAYOUTS[it["layout_name"]]
    x = dataset.load_ptbxl_signal(db.root, db.meta.loc[it["record"], "filename_hr"])
    if lay.family == "6x1":  # the page shows 5 s; resampled so that n = 5000 covers it, as D2's 1000 Hz records do
        from cardiosense_ml.vision.digitisers import resample_nan

        x = resample_nan(x[:2500], 5000)
    return x, layouts.printed_window(lay, 5000, it["fs"])


def one(job):
    it, est = job
    x, m = truth(it)
    return {"key": it["key"], **labels.score(x, est, m, it["fs"])}


# %%
out = open("/kaggle/working/labels.jsonl", "w")
# items.jsonl marks a set of labels, whatever its folder is called: attached as a kernel output it sits in
# labels_<part>/, but a Kaggle DATASET flattens the folder away, and a cancelled kernel can only be passed on
# as a dataset (23 Dec 2026).
found = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/items.jsonl", recursive=True)})
print("label sets found:", found, flush=True)
if not found:
    raise SystemExit("no items.jsonl under /kaggle/input: attach the labelling job's output or its dataset")
for d in found:
    items = [json.loads(ln) for ln in open(f"{d}/items.jsonl")]
    info, sig = worker.load_infos(d), worker.load_signals(d)
    todo = [(it, sig.get(it["key"])) for it in items if it["key"] in info]
    print(d, len(items), "items,", len(todo), "digitised", flush=True)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for k, r in enumerate(ex.map(one, todo, chunksize=16)):
            i = info[r["key"]]
            r |= {k2: i.get(k2) for k2 in ("layout", "cost", "labels_found", "rows", "px_per_mm", "error", "h", "w")}
            out.write(json.dumps(r) + "\n")
            if k % 500 == 0:
                print(k, round(time.time() - T0), "s", flush=True)
out.close()
print("done", round((time.time() - T0) / 60), "min")
