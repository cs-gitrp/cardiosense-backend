"""Kaggle CPU job (internet on): Open-ECG-Digitizer (Akershus), seed 42, on the D0 + D1 sample (bench.SAMPLE).

Output /kaggle/working/digit: signals/*.npz (digitised [n, 12] mV, NaN = not recovered), metrics.jsonl, run_*.json.
"""
import glob
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import bench  # noqa: E402

base = bench.database_root()
# records interleaved (D0, D1, D0, ...) so a time-budget stop still leaves both sources and every variant balanced
d0, d1 = bench.standard_items(base, "D0"), bench.standard_items(base, "D1")
by_rec = lambda items: [[it for it in items if it["record"] == r] for r in dict.fromkeys(it["record"] for it in items)]  # noqa: E731
items = [it for pair in zip(by_rec(d0), by_rec(d1)) for group in pair for it in group]
assert len(items) == len(d0) + len(d1)
print(len(items), "items", flush=True)
bench.run(base, "open-ecg-digitizer", items, (42,), "/kaggle/working/digit", group="d0d1", budget_s=2.75 * 3600,
          t_start=T0)
