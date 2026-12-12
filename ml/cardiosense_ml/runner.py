"""Run a training plan inside a Kaggle job: several (task, arch, seed) runs, then evaluation.

A plan is a list of dicts with TrainConfig fields. Runs that already finished (summary.json present in an
attached earlier output) are skipped, so a plan can be split across sessions.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

ECGFOUNDER_URL = "https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth"


def find(pattern: str) -> Path:
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


def fetch_ecgfounder(dest: Path) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "12_lead_ECGFounder.pth"
    if not path.exists():
        urllib.request.urlretrieve(ECGFOUNDER_URL, path)
    return str(path)


def run_plan(plan: list[dict], out: str = "/kaggle/working/results", budget_hours: float = 11.0) -> None:
    from .evaluate import evaluate
    from .train import TrainConfig, train

    t0 = time.time()
    try:
        cache = find("ptbxl/manifest.json").parent
    except FileNotFoundError:  # no prepared cache attached: build the 100 Hz one here (about 10 minutes)
        from .data.prepare import prepare

        cache = Path("/kaggle/temp/ptbxl")
        needs_500 = any(spec.get("arch") == "ecgfounder" for spec in plan)
        prepare(find("ptbxl_database.csv").parent, cache, with_500=needs_500, workers=os.cpu_count() or 4)
        print(f"prepared cache in {(time.time() - t0) / 60:.1f} min", flush=True)
    out_p = Path(out)
    # carry over finished runs from earlier sessions of the same plan
    for prev in glob.glob("/kaggle/input/**/results/runs/*/summary.json", recursive=True):
        d = Path(prev).parent
        target = out_p / "runs" / d.name
        if not target.exists():
            shutil.copytree(d, target)
    print(f"cache {cache}; {len(plan)} planned runs; GPU: {os.popen('nvidia-smi -L').read().strip()}", flush=True)
    for spec in plan:
        cfg = TrainConfig(**spec)
        if (out_p / "runs" / cfg.run_name / "summary.json").exists():
            print(f"skip {cfg.run_name} (done)", flush=True)
            continue
        hours = (time.time() - t0) / 3600
        if hours > budget_hours:
            print(f"stopping: {hours:.1f} h used, budget {budget_hours} h", flush=True)
            break
        if cfg.arch == "ecgfounder" and not cfg.checkpoint:
            cfg.checkpoint = fetch_ecgfounder(Path("/kaggle/temp/ecgfounder"))
        train(cfg, cache, out_p)
    evaluate(out_p / "runs", cache / "meta.csv", out_p, n_boot=1000)
    (out_p / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"plan finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
