"""Run a training plan inside a Kaggle GPU job, using every GPU in the session, then end at once.

Kaggle counts GPU quota by session time, and a GPU session has two T4s, so the plan is split across both
(one worker process per GPU). Evaluation (CPU work) is not done here: `kaggle/job_evaluate.py` runs it in a CPU
session, so the GPU session ends as soon as training ends. Runs that already finished in an attached earlier
output are skipped, so a plan can be split across sessions.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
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


def split_plan(plan: list[dict], n: int) -> list[list[dict]]:
    """Greedy balance by a rough cost (epochs x architecture weight) across n workers."""
    weight = {"xresnet1d101": 5.0, "xresnet1d50": 3.0, "inception1d": 1.5, "resnet1d_wang": 1.0, "ecgfounder": 12.0}
    buckets = [[] for _ in range(n)]
    load = [0.0] * n
    for spec in sorted(plan, key=lambda s: -weight.get(s.get("arch", ""), 2.0) * s.get("epochs", 50)):
        i = load.index(min(load))
        buckets[i].append(spec)
        load[i] += weight.get(spec.get("arch", ""), 2.0) * spec.get("epochs", 50)
    return [b for b in buckets if b]


def run_specs(specs: list[dict], cache: Path, out: Path, deadline: float) -> None:
    """Worker: train specs one after another (one GPU)."""
    from .train import TrainConfig, train

    for spec in specs:
        cfg = TrainConfig(**spec)
        if (out / "runs" / cfg.run_name / "summary.json").exists():
            print(f"skip {cfg.run_name} (done)", flush=True)
            continue
        if time.time() > deadline:
            print(f"stopping before {cfg.run_name}: time budget used", flush=True)
            break
        if cfg.arch == "ecgfounder" and not cfg.checkpoint:
            cfg.checkpoint = fetch_ecgfounder(Path("/kaggle/temp/ecgfounder"))
        try:
            train(cfg, cache, out)
        except RuntimeError as e:  # a diverged run is recorded and the plan goes on
            print(f"FAILED {cfg.run_name}: {e}", flush=True)
            (out / "failed").mkdir(parents=True, exist_ok=True)
            (out / "failed" / f"{cfg.run_name}.txt").write_text(str(e))


def run_plan(plan: list[dict], out: str = "/kaggle/working/results", budget_hours: float = 11.0) -> None:
    import torch

    t0 = time.time()
    deadline = t0 + budget_hours * 3600
    try:
        cache = find("ptbxl/manifest.json").parent
    except FileNotFoundError:  # no prepared cache attached: build it here
        from .data.prepare import prepare

        cache = Path("/kaggle/temp/ptbxl")
        needs_500 = any(spec.get("arch") == "ecgfounder" for spec in plan)
        prepare(find("ptbxl_database.csv").parent, cache, with_500=needs_500, workers=os.cpu_count() or 4)
        print(f"prepared cache in {(time.time() - t0) / 60:.1f} min", flush=True)
    out_p = Path(out)
    for prev in glob.glob("/kaggle/input/**/results/runs/*/summary.json", recursive=True):
        d = Path(prev).parent
        target = out_p / "runs" / d.name
        if not target.exists():
            shutil.copytree(d, target)
    (out_p).mkdir(parents=True, exist_ok=True)
    (out_p / "plan.json").write_text(json.dumps(plan, indent=1))
    n_gpu = max(1, torch.cuda.device_count())
    groups = split_plan(plan, n_gpu)
    print(f"cache {cache}; {len(plan)} planned runs on {n_gpu} GPU(s): {[len(g) for g in groups]}", flush=True)
    if len(groups) == 1:
        run_specs(groups[0], cache, out_p, deadline)
    else:
        procs = []
        for gpu, specs in enumerate(groups):
            spec_file = Path(f"/kaggle/temp/specs_{gpu}.json")
            spec_file.parent.mkdir(parents=True, exist_ok=True)
            spec_file.write_text(json.dumps(specs))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "cardiosense_ml", "run-specs", "--specs", str(spec_file), "--cache", str(cache),
                 "--out", str(out_p), "--deadline", str(deadline)], env=env, cwd=str(Path(__file__).parents[1])))
        codes = [p.wait() for p in procs]
        print(f"workers finished with exit codes {codes}", flush=True)
    print(f"training finished in {(time.time() - t0) / 3600:.2f} h; evaluate in a CPU job (kaggle/job_evaluate.py)",
          flush=True)
