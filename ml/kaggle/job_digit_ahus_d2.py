"""Kaggle CPU job (internet on): Open-ECG-Digitizer (Akershus), seed 42, on all D2 ECGs (both pages, 3 captures).

Output /kaggle/working/digit: signals/*.npz (digitised [n, 12] mV, NaN = not recovered), metrics.jsonl, pages.jsonl,
run_*.json.
"""
import glob
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import bench  # noqa: E402

base = bench.database_root()
items = bench.standard_items(base, "D2")
print(len(items), "items", flush=True)
bench.run(base, "open-ecg-digitizer", items, (42,), "/kaggle/working/digit", group="d2", budget_s=2.75 * 3600,
          t_start=T0)
