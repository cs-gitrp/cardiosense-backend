"""Kaggle CPU job (internet on): Open-ECG-Digitizer (Akershus), seed 42, shard 'd2b' of the benchmark sample
(cardiosense_ml.vision.bench.SHARDS).

Output /kaggle/working/digit: signals/*.npz (digitised [n, 12] mV, NaN = not recovered), metrics.jsonl,
pages.jsonl (D2), run_*.json.
"""
import glob
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import bench  # noqa: E402

base = bench.database_root()
items = bench.shard_items(base, "d2b")
print(len(items), "items", flush=True)
bench.run(base, "open-ecg-digitizer", items, (42,), "/kaggle/working/digit", group="d2b", budget_s=2.8 * 3600,
          chunk=12, t_start=T0)
