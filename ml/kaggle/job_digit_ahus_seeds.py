"""Kaggle CPU job (internet on): Open-ECG-Digitizer (Akershus) with seeds 43 and 44 on the seed subset
(bench.SEED_SUBSET; seed 42 of the same images comes from shard d0a), plus seed 42 again on the first 8 images to
check that a run reproduces across Kaggle sessions.

Output /kaggle/working/digit: signals/*.npz per seed, metrics.jsonl, run_*.json.
"""
import glob
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import bench  # noqa: E402

base = bench.database_root()
items = bench.seed_items(base)
print(len(items), "items", flush=True)
bench.run(base, "open-ecg-digitizer", items[:8], (42,), "/kaggle/working/digit", group="repro", budget_s=2.8 * 3600,
          chunk=12, t_start=T0)
bench.run(base, "open-ecg-digitizer", items, bench.SEED_SUBSET["seeds"], "/kaggle/working/digit", group="seeds",
          budget_s=2.8 * 3600, chunk=12, t_start=T0)
