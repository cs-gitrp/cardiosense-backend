"""Install and run the two open ECG digitisers on a Kaggle CPU machine.

Both tools are pinned to a commit, run in their own virtual environment (made with `uv`, so their pinned Python and
libraries never touch the Kaggle image), and their model weights are fetched from GitHub's LFS media server and checked
against the SHA-256 in the repository's LFS pointer files.

- Akershus Open-ECG-Digitizer (Stenhede et al., npj Digit Med 2026; CC BY-SA 4.0): run through its own CLI
  (`python -m src.digitize`), unchanged, with its seeded randomness (`--seed`).
- Oxford ECG-Digitiser (Krones et al., PhysioNet Challenge 2024 winner; BSD-2): run through `oxford_driver.py`, which
  repeats the tool's own `run()` per image but loads the nnU-Net once and keeps the per-lead vectors before the tool
  pads them and replaces "not recovered" by 0 mV (see that file).

Nothing here is imported by the product; it only runs inside the Kaggle jobs (`ml/kaggle/job_digit_*.py`).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AHUS = {
    "name": "open-ecg-digitizer",
    "repo": "https://github.com/Ahus-AIM/Open-ECG-Digitizer",
    "slug": "Ahus-AIM/Open-ECG-Digitizer",
    "commit": "345f44e3f94769be6c7eef43d30ec71a887d5fca",  # v1.9.4, 25 Nov 2026
    "python": "3.12",
    "weights": {
        "weights/unet_weights_07072025.pt": "17fe7071ef270102631306127262fc08c250d79d4e3aeb572ab1719dd34d320b",
        "weights/lead_name_unet_weights_07072025.pt": "840bd6bf2433ee6c22db67f57c861d9d427f29e10a32eeb334f0bcf061b175a2",
    },
    "packages": ["numpy", "scipy", "scikit-image", "scikit-learn", "matplotlib", "tqdm", "yacs", "pyyaml", "pillow",
                 "opencv-python-headless", "torch-tps", "networkx"],
}
OXFORD = {
    "name": "oxford-ecg-digitiser",
    "repo": "https://github.com/felixkrones/ECG-Digitiser",
    "slug": "felixkrones/ECG-Digitiser",
    "commit": "e6f62aa776f105e4c7b04f21669da4d4f0df370b",  # 18 Jun 2025
    "python": "3.11",
    "weights": {
        "models/M3/nnUNet_results/Dataset500_Signals/nnUNetTrainer__nnUNetPlans__2d/fold_all/checkpoint_final.pth":
            "8e4bae0b568b91ee26bc29841ba2a1d9eb5571149f19a009459c85342375cffb",
    },
    # the tool's requirements.txt pins numpy 1.26 / opencv 4.9 / scikit-image 0.23; tensorflow etc. are not imported
    # by the digitisation path and are left out
    "packages": ["numpy==1.26.4", "opencv-python-headless==4.9.0.80", "scikit-image==0.23.2", "matplotlib==3.8.4",
                 "tqdm", "wfdb==4.1.2", "pandas==2.2.2", "pillow"],
}
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def sh(cmd: list[str] | str, cwd: str | Path | None = None, env: dict | None = None, check: bool = True,
       capture: bool = False) -> subprocess.CompletedProcess:
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    # a Jupyter kernel sets MPLBACKEND to its inline backend, which the tools' own environments cannot load:
    # inherited by a child process it makes matplotlib (and the tool) fail at import. Always use the file backend.
    env = {**(os.environ if env is None else env), "MPLBACKEND": "Agg"}
    return subprocess.run(cmd, cwd=cwd, env=env, check=check, shell=isinstance(cmd, str), text=True,
                          capture_output=capture)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _uv() -> str:
    exe = shutil.which("uv")
    if exe:
        return exe
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    return shutil.which("uv") or str(Path(sys.executable).parent / "uv")


@dataclass
class Tool:
    name: str
    root: Path        # repository checkout
    python: str       # interpreter of the tool's venv
    info: dict        # commit, package versions: goes into the results file


def setup(spec: dict, base: str | Path = "/tmp/digit") -> Tool:
    """Clone at the pinned commit, fetch and verify LFS weights, build the venv. Idempotent."""
    base = Path(base)
    root = base / spec["name"]
    t0 = time.time()
    if not (root / ".git").exists():
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
        sh(["git", "clone", "-q", spec["repo"], str(root)], env=env)
        sh(["git", "-c", "advice.detachedHead=false", "checkout", "-q", spec["commit"]], cwd=root, env=env)
    for rel, sha in spec["weights"].items():
        dst = root / rel
        if not dst.exists() or dst.stat().st_size < 1_000_000 or _sha256(dst) != sha:
            url = f"https://media.githubusercontent.com/media/{spec['slug']}/{spec['commit']}/{rel}"
            sh(["curl", "-sSfL", "--retry", "5", "-o", str(dst), url])
            got = _sha256(dst)
            if got != sha:
                raise RuntimeError(f"{rel}: SHA-256 {got} does not match the LFS pointer {sha}")
    uv = _uv()
    venv = base / f"venv-{spec['name']}"
    py = venv / "bin" / "python"
    if not py.exists():
        sh([uv, "venv", "-q", "--python", spec["python"], str(venv)])
        sh([uv, "pip", "install", "-q", "--python", str(py), "torch", "torchvision", "--index-url", TORCH_CPU_INDEX])
        sh([uv, "pip", "install", "-q", "--python", str(py), *spec["packages"]])
        if spec is OXFORD:
            sh([uv, "pip", "install", "-q", "--python", str(py), "./nnUNet"], cwd=root)
    versions = sh([str(py), "-c", "import sys,torch,numpy;print(sys.version.split()[0],torch.__version__,numpy.__version__)"],
                  capture=True).stdout.split()
    info = {"tool": spec["name"], "repo": spec["repo"], "commit": spec["commit"], "python": versions[0],
            "torch": versions[1], "numpy": versions[2], "weights_sha256": spec["weights"],
            "setup_seconds": round(time.time() - t0, 1)}
    print(json.dumps(info), flush=True)
    return Tool(spec["name"], root, str(py), info)


# ------------------------------------------------------------------------------------------- Open-ECG-Digitizer

AHUS_CONFIGS = {
    # the authors' configuration for ecg-image-kit style 3x4 pages (the George Moody 2024 challenge images), and for
    # the Akershus thermal-paper test set (6x1 pages, Cabrera limb page + precordial page)
    "3x4": "src/config/inference_wrapper_george-moody-2024.yml",
    "6x1": "src/config/inference_wrapper_ahus_testset.yml",
}


def run_ahus(tool: Tool, images: dict[str, str], out: str | Path, layout: str, seed: int = 42,
             target_num_samples: int | None = None, workers: int = 4) -> dict:
    """Digitise {name: image path} with the tool's CLI. Names become the output file stems.

    Returns {"seconds", "failed_reported", "log_tail"}; outputs are `<out>/<name>_timeseries_canonical.csv` (uV).
    """
    out = Path(out)
    src = out.parent / f"{out.name}_in"
    shutil.rmtree(src, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    src.mkdir(parents=True)
    for name, path in images.items():
        os.symlink(path, src / f"{name}{Path(path).suffix.lower()}")
    overrides = [f"DATA.images_path={src}", f"DATA.output_path={out}", "DATA.save_mode=timeseries_only",
                 "MODEL.KWARGS.device=cpu", "MODEL.KWARGS.config.LAYOUT_IDENTIFIER.KWARGS.device=cpu"]
    if target_num_samples:
        overrides.append(f"MODEL.KWARGS.config.LAYOUT_IDENTIFIER.KWARGS.target_num_samples={int(target_num_samples)}")
    t0 = time.time()
    r = sh([tool.python, "-m", "src.digitize", "--config", AHUS_CONFIGS[layout], "--seed", str(seed),
            "--signal-workers", str(workers), "--plot-workers", "0", *overrides], cwd=tool.root, check=False,
           capture=True)
    log = (r.stdout or "") + (r.stderr or "")
    (out.parent / f"{out.name}.log").write_text(log)
    failed = [ln for ln in log.splitlines() if ln.startswith("Error processing")]
    return {"seconds": round(time.time() - t0, 1), "returncode": r.returncode, "failed_reported": failed,
            "log_tail": log[-3000:]}


def read_ahus_csv(path: str | Path) -> np.ndarray | None:
    """[n, 12] float32 in uV (the tool's unit), standard lead order, NaN where nothing was traced."""
    path = Path(path)
    if not path.exists():
        return None
    header = path.open().readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2).astype(np.float32)
    from .digitisers import LEADS

    out = np.full((data.shape[0], 12), np.nan, np.float32)
    for j, name in enumerate(header):
        out[:, LEADS.index(name)] = data[:, j]
    return out


# ------------------------------------------------------------------------------------------- Oxford ECG-Digitiser

def run_oxford(tool: Tool, images: dict[str, str], out: str | Path, threads: int = 4,
               disable_tta: bool = False, time_budget_s: float | None = None) -> dict:
    """Digitise {name: image path} with oxford_driver.py; outputs `<out>/<name>.npz` (per-lead vectors in mV)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "_images.json"
    listing.write_text(json.dumps(images))
    driver = Path(__file__).with_name("oxford_driver.py")
    cmd = [tool.python, str(driver), "--images", str(listing), "--out", str(out), "--model", "models/M3",
           "--threads", str(threads)]
    if disable_tta:
        cmd.append("--disable-tta")
    if time_budget_s:
        cmd += ["--time-budget", str(time_budget_s)]
    t0 = time.time()
    r = sh(cmd, cwd=tool.root, check=False, capture=True)
    log = (r.stdout or "") + (r.stderr or "")
    (out / "_driver.log").write_text(log)
    return {"seconds": round(time.time() - t0, 1), "returncode": r.returncode, "log_tail": log[-3000:]}
