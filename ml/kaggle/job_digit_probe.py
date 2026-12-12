"""Kaggle CPU job (internet on): install both ECG digitisers and time them on a handful of images.

Saves the raw tool outputs and the true signals of those records under /kaggle/working/probe, so the adapters can be
written and tested against real outputs before the full benchmark runs.
"""
import glob
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.vision import tools  # noqa: E402

OUT = "/kaggle/working/probe"
os.makedirs(OUT, exist_ok=True)
base = os.path.dirname(glob.glob("/kaggle/input/**/D0", recursive=True)[0])
print("db", base, "cpus", os.cpu_count(), "python", sys.version.split()[0], flush=True)
os.system("free -g; df -h /tmp /kaggle/working | tail -2; uname -a")

recs = {"D0": "D0_000022", "D1": "D1_000001", "D2": "D2_000001"}
for src, rec in recs.items():
    for f in glob.glob(f"{base}/{src}/{rec}/{rec}.*"):
        shutil.copy(f, OUT)
img = lambda src, rec, suffix: glob.glob(f"{base}/{src}/{rec}/{rec}_{suffix}.*")[0]

summary = {}
t0 = time.time()
ahus = tools.setup(tools.AHUS)
summary["ahus_setup"] = ahus.info
r = tools.run_ahus(ahus, {"D0_000022_02": img("D0", "D0_000022", "02"), "D0_000022_06": img("D0", "D0_000022", "06"),
                          "D0_000022_10": img("D0", "D0_000022", "10"), "D1_000001_04": img("D1", "D1_000001", "04")},
                   "/tmp/ahus_3x4_s42", "3x4", seed=42, target_num_samples=5000)
summary["ahus_3x4_s42"] = {k: v for k, v in r.items() if k != "log_tail"}
print(r["log_tail"][-1500:], flush=True)
r = tools.run_ahus(ahus, {"D0_000022_02": img("D0", "D0_000022", "02"), "D0_000022_06": img("D0", "D0_000022", "06")},
                   "/tmp/ahus_3x4_s43", "3x4", seed=43, target_num_samples=5000)
summary["ahus_3x4_s43"] = {k: v for k, v in r.items() if k != "log_tail"}
d2 = {f"D2_000001_{'limb' if pg == 'l' else 'precordial'}_{v}": img("D2", "D2_000001", f"{pg}{v}")
      for pg in "lp" for v in ("00", "01")}
r = tools.run_ahus(ahus, d2, "/tmp/ahus_6x1_s42", "6x1", seed=42)
summary["ahus_6x1_s42"] = {k: v for k, v in r.items() if k != "log_tail"}
print(r["log_tail"][-1500:], flush=True)
for d in ("ahus_3x4_s42", "ahus_3x4_s43", "ahus_6x1_s42"):
    shutil.copytree(f"/tmp/{d}", f"{OUT}/{d}")
    shutil.copy(f"/tmp/{d}.log", f"{OUT}/{d}.log")

oxf = tools.setup(tools.OXFORD)
summary["oxford_setup"] = oxf.info
r = tools.run_oxford(oxf, {"D0_000022_02": img("D0", "D0_000022", "02")}, f"{OUT}/oxford_tta", threads=4)
summary["oxford_tta"] = {k: v for k, v in r.items() if k != "log_tail"}
print(r["log_tail"][-2500:], flush=True)
r = tools.run_oxford(oxf, {"D0_000022_02": img("D0", "D0_000022", "02"), "D0_000022_06": img("D0", "D0_000022", "06"),
                           "D1_000001_04": img("D1", "D1_000001", "04")}, f"{OUT}/oxford_notta", threads=4,
                     disable_tta=True)
summary["oxford_notta"] = {k: v for k, v in r.items() if k != "log_tail"}
print(r["log_tail"][-2500:], flush=True)
summary["total_seconds"] = round(time.time() - t0, 1)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
