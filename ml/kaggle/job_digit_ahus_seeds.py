"""Kaggle CPU job (internet on): Open-ECG-Digitizer (Akershus) with seeds 42, 43, 44 on the seed subset
(bench.SEED_SUBSET: 30 D0 records x 4 variants), then the between-seed variation per item.

Output /kaggle/working/digit: signals/*.npz per seed, metrics.jsonl, seed_variability.jsonl, run_*.json.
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
seeds = bench.SEED_SUBSET["seeds"]
print(len(items), "items x", len(seeds), "seeds", flush=True)
bench.run(base, "open-ecg-digitizer", items, seeds, "/kaggle/working/digit", group="seeds", budget_s=2.75 * 3600,
          t_start=T0)
bench.seed_variability("/kaggle/working/digit", "open-ecg-digitizer", seeds, items)
