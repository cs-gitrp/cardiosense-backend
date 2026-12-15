"""Kaggle CPU job (internet on): Oxford ECG-Digitiser (PhysioNet Challenge 2024 winner) on the small CPU-feasible
sample (bench.OXFORD_SUBSET), without test-time mirroring (4x faster on CPU; on the probe image the mean SNR was
16.91 dB without and 17.00 dB with it). The tool is built for GPUs; this is a sample, not the full benchmark.

Output /kaggle/working/digit: signals/*.npz, metrics.jsonl, run_*.json.
"""
import glob
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import bench  # noqa: E402

base = bench.database_root()
items = bench.oxford_items(base)
print(len(items), "items", flush=True)
bench.run(base, "oxford-ecg-digitiser", items, (42,), "/kaggle/working/digit", group="oxford", chunk=4,
          budget_s=2.8 * 3600, oxford_tta=False, t_start=T0)
