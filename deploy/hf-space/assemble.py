"""Assemble the Hugging Face Space folder for the CardioSense API (a Gradio Space on ZeroGPU: what free accounts
can host; the FastAPI app is the host and every model runs on the CPU, see app.py).

Usage: python deploy/hf-space/assemble.py <out-folder>
Copies only what the running API needs, checks every model file is real (not a git LFS pointer) and matches its
bundle, and writes the Space card. Pushing the folder to Hugging Face is a separate, deliberate step.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUNDLES = ["ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")


def _check_bundle(folder: Path) -> None:
    import hashlib

    b = json.loads((folder / "bundle.json").read_text())
    files = [m["file"] for m in b["models"]] if "models" in b else ["model.onnx"]
    shas = [m["sha256"] for m in b["models"]] if "models" in b else [b["model_sha256"]]
    for f, sha in zip(files, shas):
        data = (folder / f).read_bytes()
        if data[:40].startswith(b"version https://git-lfs"):
            raise SystemExit(f"{folder / f} is a git LFS pointer: run `git lfs pull` first")
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{folder / f} does not match its bundle.json")


def assemble(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "ml").mkdir(parents=True)
    shutil.copytree(REPO / "api", out / "api", ignore=SKIP)
    shutil.copytree(REPO / "ml" / "cardiosense_ml", out / "ml" / "cardiosense_ml", ignore=SKIP)
    shutil.copytree(REPO / "ml" / "samples", out / "ml" / "samples")
    (out / "ml" / "results" / "clinical").mkdir(parents=True)
    for f in ("clinical_model.joblib", "model_card.md"):
        shutil.copy(REPO / "ml" / "results" / "clinical" / f, out / "ml" / "results" / "clinical" / f)
    for name in BUNDLES:
        src = REPO / "ml" / "registry" / name
        if not src.exists():
            raise SystemExit(f"bundle {name} is not in ml/registry yet")
        _check_bundle(src)
        shutil.copytree(src, out / "ml" / "registry" / name)
    w = out / "ml" / "cardiosense_ml" / "delineation" / "weights" / "delinnet.onnx"
    if w.read_bytes()[:40].startswith(b"version https://git-lfs"):
        raise SystemExit("delinnet.onnx is a git LFS pointer: run `git lfs pull` first")
    for src, dst in (("app.py", "app.py"), ("SPACE_README.md", "README.md")):  # LF, whatever git checked out
        text = (HERE / src).read_text(encoding="utf-8").replace("\r\n", "\n")
        (out / dst).write_bytes(text.encode("utf-8"))
    # the platform installs gradio, spaces and huggingface_hub itself: pinning them breaks the Space runtime
    # ZeroGPU runs Python 3.10, so the Space has its own 3.10-safe pins (see requirements-space.txt)
    reqs = [l for l in (HERE / "requirements-space.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    (out / "requirements.txt").write_bytes(("\n".join(reqs) + "\n").encode("utf-8"))
    (out / ".gitattributes").write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.joblib filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.dat binary\n*.hea text eol=lf\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"assembled {out} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
