"""Run the pinned digitiser over many images on Kaggle GPUs: several processes per T4, each with its own model.

Nothing here is imported by the product. `run` writes, as it goes, one .npz of signals (int16 microvolts, with
-32768 = not recovered) and one .jsonl of details per process, so a stopped job keeps what it finished and a rerun
skips it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

NAN16 = -32768
PACKAGES = ["torch-tps", "yacs", "pyyaml", "networkx", "scikit-image", "opencv-python-headless"]


def setup_tool(base: str = "/tmp/digit") -> str:
    """The pinned checkout with verified weights, usable from this interpreter (CUDA torch). Returns its path."""
    from .. import tools

    spec = tools.AHUS
    root = Path(base) / spec["name"]
    if not (root / ".git").exists():
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
        tools.sh(["git", "clone", "-q", spec["repo"], str(root)], env=env)
        tools.sh(["git", "-c", "advice.detachedHead=false", "checkout", "-q", spec["commit"]], cwd=root, env=env)
    for rel, sha in spec["weights"].items():
        dst = root / rel
        if not dst.exists() or dst.stat().st_size < 1_000_000:
            tools.sh(["curl", "-sSfL", "--retry", "5", "-o", str(dst),
                      f"https://media.githubusercontent.com/media/{spec['slug']}/{spec['commit']}/{rel}"])
        if tools._sha256(dst) != sha:
            raise RuntimeError(f"{rel}: not the pinned weights")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *PACKAGES], check=True)
    return str(root)


def to_int16(x: np.ndarray) -> np.ndarray:
    v = np.where(np.isfinite(x), np.clip(np.round(x * 1000), -32767, 32767), NAN16)
    return v.astype(np.int16)


def from_int16(x: np.ndarray) -> np.ndarray:
    return np.where(x == NAN16, np.nan, x.astype(np.float32) / 1000.0)


def _read(path: str, data: bytes | None) -> np.ndarray:
    import cv2

    buf = np.fromfile(path, np.uint8) if data is None else np.frombuffer(data, np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # applies EXIF orientation, as the product's load_page does
    if im is None:
        raise ValueError(f"cannot decode {path}")
    h, w = im.shape[:2]
    s = min(1.0, 4000 / max(h, w))  # photo.MAX_SIDE
    if s < 1:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return im[..., ::-1].copy()


def _main(rank: int, gpu: int, items: list[dict], tool: str, out: str, deadline: float, chunk: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MPLBACKEND"] = "Agg"
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from . import labels

    sigs, rows, part = {}, [], 0
    d = Path(out)

    def flush():
        nonlocal sigs, rows, part
        if rows:
            stamp = f"{zlib.crc32(rows[0]['key'].encode()):08x}_{rank}_{part}"
            np.savez_compressed(d / f"sig_{stamp}.npz", **sigs)
            with open(d / f"info_{stamp}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        sigs, rows, part = {}, [], part + 1

    for it in items:
        if time.time() > deadline:
            break
        try:
            rgb = _read(it["path"], None)
        except Exception as e:
            print("unreadable image", it["key"], e, flush=True)
            continue
        est, info = labels.digitise(rgb, tool, "cuda", it["family"], it["n"], tuple(it["leads"]))
        if info.get("error", "").startswith(("OutOfMemoryError", "AcceleratorError")):  # ours, not the tool's
            torch.cuda.empty_cache()
            print("GPU memory", it["key"], info["error"], flush=True)
            continue
        rows.append({"key": it["key"], "h": rgb.shape[0], "w": rgb.shape[1], **info})
        if est is not None:
            sigs[it["key"]] = to_int16(est)
        if len(rows) >= chunk:
            flush()
            print(f"[{rank}] {it['key']} {info.get('seconds')} s", flush=True)
    flush()


def load_infos(out: str | Path) -> dict[str, dict]:
    res = {}
    for p in sorted(Path(out).glob("info_*.jsonl")):
        for ln in p.read_text().splitlines():
            r = json.loads(ln)
            res[r["key"]] = r
    return res


def load_signals(out: str | Path) -> dict[str, np.ndarray]:
    res = {}
    for p in sorted(Path(out).glob("sig_*.npz")):
        z = np.load(p)
        res.update({k: from_int16(z[k]) for k in z.files})
    return res


def run(items: list[dict], tool: str, out: str, per_gpu: int = 2, budget_s: float = 8 * 3600, chunk: int = 20) -> dict:
    """items: [{key, path, family, n, leads}]. Returns {key: details} for everything in `out`."""
    import multiprocessing as mp

    import torch

    Path(out).mkdir(parents=True, exist_ok=True)
    done = load_infos(out)
    todo = [it for it in items if it["key"] not in done]
    gpus = torch.cuda.device_count()
    assert gpus, "no GPU"
    n = gpus * per_gpu
    deadline = time.time() + budget_s
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_main, args=(i, i % gpus, todo[i::n], tool, out, deadline, chunk)) for i in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    bad = [p.exitcode for p in ps if p.exitcode]
    if bad:
        print("worker exit codes", bad, flush=True)
    return load_infos(out)
