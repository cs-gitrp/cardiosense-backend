"""Kaggle GPU job (T4 x2, internet on): how fast can the pinned digitiser label images on a T4, and does it give the
same answer there as on the CPU runs of the benchmark? Sizes the camera coach's label budget; no model, no choice of
any rule.

1. Open-ECG-Digitizer (345f44e, weights checked) in Kaggle's own Python with CUDA torch, through the served runner.
2. D0 fold-10 benchmark images (3 records x 6 variants): SNR next to the benchmark's stored CPU numbers.
3. Throughput with 1, 2 and 3 worker processes per GPU.
4. crop=True scoring against the official computation.
Output /kaggle/working/probe.json.
"""
# %% Setup
import glob
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

T0 = time.time()
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
from cardiosense_ml.vision import bench, tools  # noqa: E402
from cardiosense_ml.vision import digitisers as dg  # noqa: E402
from cardiosense_ml.vision.coach import labels, worker  # noqa: E402

TOOL = worker.setup_tool()
print("CPUs", os.cpu_count(), "setup", round(time.time() - T0), "s", flush=True)
BASE = bench.database_root()

# %% The images
recs = bench.sampled_records(BASE, "D0")[:3]
items = [{"key": f"{r}_{v}", "path": bench.image_path(BASE, "D0", r, v), "family": "3x4", "n": 5000,
          "leads": list(labels.LEADS)} for r in recs for v in ("02", "04", "06", "07", "10", "11")]

# %% Throughput
out = {"items": {}, "throughput": {}}
for per_gpu in (1, 2, 3):
    t = time.time()
    res = worker.run(items, TOOL, f"/kaggle/working/p{per_gpu}", per_gpu=per_gpu)
    dt = time.time() - t
    out["throughput"][per_gpu] = {"images": len(res), "wall_s": round(dt, 1), "s_per_image": round(dt / len(res), 2)}
    print(per_gpu, out["throughput"][per_gpu], flush=True)
    if per_gpu == 1:
        for k, info in res.items():
            out["items"][k] = info
print(json.dumps({k: v.get("times") for k, v in list(out["items"].items())[:6]}, indent=1))

# %% Scores
sig = worker.load_signals("/kaggle/working/p1")
for it in items:
    true, fs = bench.load_truth(BASE, "D0", it["key"][:9])
    mask = dg.printed_mask("3x4", len(true), fs)
    t = time.time()
    a = labels.score(true, sig.get(it["key"]), mask, fs, crop=True)
    tc = time.time() - t
    row = {"page_snr": a["page_snr"], "crop_s": round(tc, 2)}
    if it["key"].endswith(("_02", "_06")):
        row["page_snr_official"] = labels.score(true, sig.get(it["key"]), mask, fs, crop=False)["page_snr"]
    out["items"][it["key"]].update(row)
    print(it["key"], row, flush=True)
json.dump(out, open("/kaggle/working/probe.json", "w"), indent=1)
print("total", round((time.time() - T0) / 60, 1), "min")
