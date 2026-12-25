"""Assemble the Hugging Face Space folder for the CardioSense API (a Gradio Space on ZeroGPU: what free accounts
can host; the FastAPI app is the host and every model runs on the CPU, see app.py).

Usage: python deploy/hf-space/assemble.py <out-folder> [--digitiser <Open-ECG-Digitizer checkout>]
Copies only what the running API needs, checks every model file is real (not a git LFS pointer) and matches its
bundle, and writes the Space card. Pushing the folder to Hugging Face is a separate, deliberate step.

--digitiser adds photo reading: the tool's code, LICENSE and README unchanged (CC BY-SA 4.0 asks for attribution and
for changes to be marked: there are none; our layout list is a separate, marked file), its two weight files checked
against the pinned SHA-256, the photo requirements, and packages.txt (libGL for OpenCV). app.py turns photo reading on
when `digitiser/open-ecg-digitizer` is present.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUNDLES = ["ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1", "ptbxl71-combined-wander-v1",
           "ptbxl71-light-wander-v1"]
# shipped only if they passed their pre-registered checks; the API serves the reading without them
OPTIONAL = ["heart-age-v1", "classical-ptbxl-v1"]
# Data, not models: a card.json and no bundle.json. name -> the card key holding {file, sha256}
DATA = {"normal-twin-v1": "library",  # the normal twin's library
        "map-neighbours-v1": "bundle"}  # the average beat of every recording on the model's map
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")


def _check_bundle(folder: Path) -> None:
    import hashlib

    b = json.loads((folder / "bundle.json").read_text())
    models = b["models"] if "models" in b else [b["model"]] if "model" in b else None  # heart age: one "model"
    if "files" in b:  # the classical reader: every file by name
        models = [{"file": f, "sha256": v["sha256"]} for f, v in b["files"].items()]
    files = [m["file"] for m in models] if models else ["model.onnx"]
    shas = [m["sha256"] for m in models] if models else [b["model_sha256"]]
    for f, sha in zip(files, shas):
        data = (folder / f).read_bytes()
        if data[:40].startswith(b"version https://git-lfs"):
            raise SystemExit(f"{folder / f} is a git LFS pointer: run `git lfs pull` first")
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{folder / f} does not match its bundle.json")


def add_data(out: Path) -> None:
    """Every DATA bundle, each checked against its own card before it is copied."""
    import hashlib

    for name, key in DATA.items():
        src = REPO / "ml" / "registry" / name
        if not (src / "card.json").exists():
            raise SystemExit(f"{name} is not in ml/registry")
        f = json.loads((src / "card.json").read_text(encoding="utf-8"))[key]
        if hashlib.sha256((src / f["file"]).read_bytes()).hexdigest() != f["sha256"]:
            raise SystemExit(f"{src / f['file']} does not match its card.json (a git LFS pointer? run `git lfs pull`)")
        shutil.copytree(src, out / "ml" / "registry" / name)


def add_digitiser(out: Path, tool: Path) -> None:
    sys.path.insert(0, str(REPO / "ml" / "cardiosense_ml" / "vision"))
    import open_ecg_runner  # numpy only at import

    open_ecg_runner.check_tool(tool)  # pinned weights (SHA-256) and the LICENSE file present
    head = (tool / ".git" / "HEAD")
    if head.exists() and open_ecg_runner.COMMIT not in head.read_text():
        raise SystemExit(f"{tool} is not checked out at {open_ecg_runner.COMMIT}")
    dst = out / "digitiser" / "open-ecg-digitizer"
    shutil.copytree(tool / "src", dst / "src", ignore=SKIP)
    for f in ("LICENSE", "README.md"):
        shutil.copy(tool / f, dst / f)
    (dst / "weights").mkdir()
    for rel in open_ecg_runner.WEIGHTS:
        shutil.copy(tool / rel, dst / rel)
    (dst / "PINNED.txt").write_text(f"Ahus-AIM/Open-ECG-Digitizer @ {open_ecg_runner.COMMIT}, unchanged.\n"
                                    "Licence: CC BY-SA 4.0 (LICENSE). Stenhede et al., npj Digital Medicine 2026.\n")
    (out / "packages.txt").write_text("libgl1\nlibglib2.0-0\n")


def assemble(out: Path, digitiser: Path | None = None) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "ml").mkdir(parents=True)
    shutil.copytree(REPO / "api", out / "api", ignore=SKIP)
    shutil.copytree(REPO / "ml" / "cardiosense_ml", out / "ml" / "cardiosense_ml", ignore=SKIP)
    shutil.copytree(REPO / "ml" / "samples", out / "ml" / "samples")
    (out / "ml" / "results" / "clinical").mkdir(parents=True)
    for f in ("clinical_model.joblib", "model_card.md"):
        shutil.copy(REPO / "ml" / "results" / "clinical" / f, out / "ml" / "results" / "clinical" / f)
    # what the evidence endpoints, the map and the "likely or possible" wording read
    shutil.copytree(REPO / "ml" / "results" / "evidence", out / "ml" / "results" / "evidence", ignore=SKIP)
    # what GET /v1/guide/model and GET /v1/image/model serve; without them the Space answers 503 there, and the
    # website's evidence page would have nothing to show for CardioBot or the photo reader
    (out / "ml" / "results" / "digitisation").mkdir(parents=True, exist_ok=True)
    (out / "ml" / "results" / "external").mkdir(parents=True, exist_ok=True)
    for src in ("guide_eval_live.json", "photo_e2e_kaggle.json", "digitisation/digitisation_bench.json",
                # GET /v1/external/model: every hospital beside home on the same findings. Without these the
                # evidence page has to compare a 6-finding hospital with a 71-finding macro, which on SPH
                # Shandong turns a drop into an apparent gain (ml/FINDINGS.md, 25 Dec 2026).
                "external/external_served.json", "external/external_served_ningbo.json",
                "external/external_served_sph.json",
                # the one interval per hospital: resampled over whole ECGs, so the card can show a range
                "external/external_macro.json"):
        f = REPO / "ml" / "results" / src
        if not f.exists():
            raise SystemExit(f"ml/results/{src} is missing: the measured cards would be 503 on the Space")
        if src == "guide_eval_live.json":
            # a Space's files are public: the counts travel, the failing questions and the answers they got do not
            run = json.loads(f.read_text(encoding="utf-8"))
            (out / "ml" / "results" / src).write_text(
                json.dumps({k: v for k, v in run.items() if k != "failures"}, indent=1), encoding="utf-8")
        else:
            shutil.copy(f, out / "ml" / "results" / src)
    # GET /v1/research reads a figure out of each file its register points at, and serves the findings log itself.
    # Whatever the register names has to travel, or the research page shows cards with their numbers missing.
    register = json.loads((REPO / "ml/cardiosense_ml/research/experiments.json").read_text(encoding="utf-8"))
    for name in sorted({p.split(":")[0] for e in register["experiments"] for p in (e.get("numbers") or {}).values()}):
        f, dst = REPO / "ml" / "results" / name, out / "ml" / "results" / name
        if not f.exists():
            raise SystemExit(f"ml/results/{name} is in the research register but not in the repo")
        if dst.exists():
            continue  # already sent, and possibly trimmed on the way (guide_eval_live.json): never overwrite that
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
    shutil.copy(REPO / "ml" / "FINDINGS.md", out / "ml" / "FINDINGS.md")
    for name in BUNDLES:
        src = REPO / "ml" / "registry" / name
        if not src.exists():
            raise SystemExit(f"bundle {name} is not in ml/registry yet")
        _check_bundle(src)
        shutil.copytree(src, out / "ml" / "registry" / name)
    for name in OPTIONAL:
        src = REPO / "ml" / "registry" / name
        if src.exists():
            _check_bundle(src)
            shutil.copytree(src, out / "ml" / "registry" / name)
        else:
            print(f"optional bundle {name} is not in ml/registry: the Space serves without it")
    add_data(out)
    w = out / "ml" / "cardiosense_ml" / "delineation" / "weights" / "delinnet.onnx"
    if w.read_bytes()[:40].startswith(b"version https://git-lfs"):
        raise SystemExit("delinnet.onnx is a git LFS pointer: run `git lfs pull` first")
    for src, dst in (("app.py", "app.py"), ("SPACE_README.md", "README.md")):  # LF, whatever git checked out
        text = (HERE / src).read_text(encoding="utf-8").replace("\r\n", "\n")
        (out / dst).write_bytes(text.encode("utf-8"))
    # the platform installs gradio, spaces and huggingface_hub itself: pinning them breaks the Space runtime.
    # The card asks for Python 3.12 (ZeroGPU builds 3.10 or 3.12; any other value silently becomes 3.10, where
    # several of these pins do not exist), so the Space runs exactly the versions the tests run on.
    req_files = ["requirements.txt"] + (["requirements-photo.txt"] if digitiser else [])
    reqs = [l for f in req_files for l in (REPO / "api" / f).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    if digitiser:
        add_digitiser(out, Path(digitiser))
    (out / "requirements.txt").write_bytes(("\n".join(reqs) + "\n").encode("utf-8"))
    # The Hub stores every binary file in LFS whatever .gitattributes says; the Space's build clones the repo with
    # these attributes, so a binary file without an LFS rule arrives as a 130-byte pointer (the demo ECGs once did).
    lfs = ("onnx", "joblib", "dat", "pt", "png", "bin", "npz")  # png: the digitiser's overlays; bin, npz: the map
    (out / ".gitattributes").write_text("".join(f"*.{e} filter=lfs diff=lfs merge=lfs -text\n" for e in lfs)
                                        + "*.hea text eol=lf\n")
    for p in out.rglob("*"):
        if p.is_file() and p.suffix[1:] not in lfs:
            try:
                p.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                raise SystemExit(f"{p.relative_to(out)} is binary but has no LFS rule in .gitattributes") from None
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"assembled {out} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--digitiser", default=None, help="Open-ECG-Digitizer checkout (pinned commit, weights pulled)")
    a = ap.parse_args()
    assemble(Path(a.out), Path(a.digitiser) if a.digitiser else None)
