"""Build the served bundles from trained runs, measuring everything through the serving path.

Every PTB-XL fold 9 / 10 record is read at 500 Hz the way an upload is (an `ECG` in mV), each model's input is built
by serving.py, and the exported ONNX file itself produces the logits. So the calibration, cut-offs, conformal fits
and test numbers in each bundle describe exactly what the API (and the browser, for the light model) computes.

Bundles written:
  combined  ECGFounder + resnet1d_wang x5 (chosen on fold 9 as the best combination; needs 10 s, all 12 leads)
  light     resnet1d_wang x5 alone (2.5 s and up; small enough for the browser)
  partial   the lead-presence-aware resnet1d_wang x2, with per-scenario numbers (printout, limb leads, lead I)
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .io.ecg import ECG

SCENARIOS = ("print3x4", "limb6", "lead1")
_W: dict = {}  # per worker process: ONNX sessions


def _init(onnx_paths: dict):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    _W.update({k: ort.InferenceSession(str(v), opts, providers=["CPUExecutionProvider"]) for k, v in onnx_paths.items()})


def _z(name: str, x: np.ndarray) -> np.ndarray:
    s = _W[name]
    return s.run(None, {s.get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]


def _record(path: str) -> dict:
    """All logits for one record, inputs built by serving.py from the 500 Hz recording."""
    from . import masks, serving
    from .data.wfdb_lite import read_record
    from .io.ecg import model_window

    sig = read_record(path)[0][:5000].astype(np.float32)
    ecg = ECG(signal=sig, fs=500.0, source="ptbxl")
    out = {"founder": _z("founder", serving.ecgfounder(ecg)[0]),
           "resnet": _z("resnet", serving.scratch(ecg)[0]),
           "resnet_hp": _z("resnet", serving.scratch_hp(ecg)[0]),  # not served; kept to report the trade-off
           "partial": _z("partial", serving.scratch(ecg, allow_missing=True)[0])}
    for sc in SCENARIOS:
        m = masks.scenario_mask(sc, len(sig))
        hidden = ECG(signal=np.where(m > 0, sig, np.nan).astype(np.float32), fs=500.0, source="ptbxl")
        out[f"partial_{sc}"] = _z("partial", serving.scratch(hidden, allow_missing=True)[0])
    return out


def find_runs(root: str, pattern: str) -> list[Path]:
    import glob

    found = {}
    for p in sorted(glob.glob(f"{root}/**/runs/{pattern}/model.pt", recursive=True)):
        found.setdefault(Path(p).parent.name, Path(p).parent)  # each run once
    return list(found.values())


LIM_DATA = ("Trained and tested only on PTB-XL (German recordings from 1984-2001, Schiller devices); "
            "other populations and devices are untested.")


def assemble(out: Path, paths: dict, run_names: dict, logits: dict, vf: int, tf: int, vy, ty, classes: list,
             names: dict) -> dict:
    """The three bundles from serving-path logits (logits[fold][key]); every choice on fold vf, numbers on tf."""
    from .diagnose import make_member_bundle

    out = Path(out)
    common = dict(classes=list(classes), names=names, val_y=vy, test_y=ty, n_boot=500)
    spec = lambda key, name, prep, fs, missing: dict(name=name, onnx=paths[key], prep=prep, fs=fs, max_seconds=10.0,
                                                     accepts_missing=missing, runs=run_names[key])
    founder = {**spec("founder", "ecgfounder", "ecgfounder", 500, False),
               "val_z": logits[vf]["founder"], "test_z": logits[tf]["founder"]}
    resnet = {**spec("resnet", "resnet1d_wang_x5", "scratch", 100, False),
              "val_z": logits[vf]["resnet"], "test_z": logits[tf]["resnet"]}
    partial = {**spec("partial", "resnet1d_wang_masked_x2", "scratch", 100, True),
               "val_z": logits[vf]["partial"], "test_z": logits[tf]["partial"]}
    return {
        "ptbxl71-combined-v1": make_member_bundle(
            out / "ptbxl71-combined-v1", name="ptbxl71-combined", version="1.1.0", models=[founder, resnet],
            limitations=[LIM_DATA, "Needs a full 12-lead recording of at least 10 s; shorter ones are read by the "
                         "light model."],
            notes="ECGFounder (fine-tuned) + resnet1d_wang x5, the best combination on PTB-XL fold 9.", **common),
        "ptbxl71-light-v1": make_member_bundle(
            out / "ptbxl71-light-v1", name="ptbxl71-light", version="1.1.0", models=[resnet], limitations=[LIM_DATA],
            notes="resnet1d_wang x5: 2.5 s and up; light enough for the browser.", **common),
        "ptbxl71-partial-v1": make_member_bundle(
            out / "ptbxl71-partial-v1", name="ptbxl71-partial", version="1.1.0", models=[partial],
            scenarios={sc: [{"val_z": logits[vf][f"partial_{sc}"], "test_z": logits[tf][f"partial_{sc}"]}]
                       for sc in SCENARIOS},
            limitations=[LIM_DATA, "Lead-presence-aware model for printouts and missing leads; accuracy depends on "
                         "which leads were recorded (shown with each reading)."],
            notes="resnet1d_wang x2 trained with lead masks.", **common),
    }


def reassemble(saved: str | Path, onnx_dir: str | Path, out: str | Path, vy=None, ty=None, classes=None,
               names=None, run_names=None) -> dict:
    """Rebuild the bundles from a saved serving_logits.npz (no re-measuring): e.g. after a calibration change."""
    z = np.load(saved)
    vy = z["val_y"] if vy is None else vy
    ty = z["test_y"] if ty is None else ty
    classes = list(z["classes"]) if classes is None else classes
    onnx_dir = Path(onnx_dir)
    paths = {"founder": onnx_dir / "ecgfounder.onnx", "resnet": onnx_dir / "resnet1d_wang_x5.onnx",
             "partial": onnx_dir / "resnet1d_wang_masked_x2.onnx"}
    keys = {k[len("fold9_"):] for k in z.files if k.startswith("fold9_")}
    logits = {f: {k: z[f"fold{f}_{k}"] for k in keys} for f in (9, 10)}
    return assemble(Path(out), paths, run_names or {k: [] for k in paths}, logits, 9, 10, vy, ty, classes, names)


def run(ptbxl_root: str | Path, runs_root: str, out: str | Path, workers: int = 4, limit: int | None = None,
        folds=(9, 10)) -> dict:
    import pandas as pd

    from . import metrics, results
    from .data.ptbxl import PTBXL
    from .export import export_founder_onnx, export_onnx, founder_parity

    out = Path(out)
    t0 = time.time()
    runs = {"founder": find_runs(runs_root, "all_ecgfounder_s*"),
            "resnet": find_runs(runs_root, "all_resnet1d_wang_s[0-9]"),
            "partial": find_runs(runs_root, "all_resnet1d_wang_masked_s*")}
    for k, v in runs.items():
        if not v:
            raise SystemExit(f"no {k} runs found under {runs_root}")
        print(k, [r.name for r in v], flush=True)
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    paths = {"founder": onnx_dir / "ecgfounder.onnx", "resnet": onnx_dir / "resnet1d_wang_x5.onnx",
             "partial": onnx_dir / "resnet1d_wang_masked_x2.onnx"}
    export_founder_onnx(runs["founder"], paths["founder"])
    export_onnx(runs["resnet"], paths["resnet"], logits=True)
    export_onnx(runs["partial"], paths["partial"], logits=True)
    print("exported", {k: f"{p.stat().st_size / 1e6:.1f} MB" for k, p in paths.items()}, flush=True)

    ds = PTBXL.load(ptbxl_root)
    y_all, classes = ds.labels("all")
    import torch

    ck_classes = list(torch.load(runs["resnet"][0] / "model.pt", map_location="cpu", weights_only=False)["classes"])
    for r in runs["founder"] + runs["partial"]:
        if list(torch.load(r / "model.pt", map_location="cpu", weights_only=False)["classes"]) != ck_classes:
            raise SystemExit(f"{r.name} has a different statement list")
    if not set(classes) <= set(ck_classes):
        raise SystemExit("PTB-XL has statements the models were not trained on")
    # the models' 71 statements, in their order; a statement absent from a subset of records is all zeros
    y_all, classes = y_all.reindex(columns=ck_classes, fill_value=0), ck_classes
    ids = {f: y_all.index[ds.meta.loc[y_all.index, "strat_fold"].eq(f).values] for f in folds}
    if limit:
        ids = {f: v[:limit] for f, v in ids.items()}
    logits = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({k: str(v) for k, v in paths.items()},)) as pool:
        for f in folds:
            rec = list(pool.map(_record, [str(ds.root / ds.meta.at[i, "filename_hr"]) for i in ids[f]], chunksize=8))
            logits[f] = {k: np.stack([r[k] for r in rec]) for k in rec[0]}
            print(f"fold {f}: {len(rec)} records ({(time.time() - t0) / 60:.1f} min)", flush=True)
    vf, tf = folds[0], folds[-1]
    vy, ty = y_all.loc[ids[vf]].to_numpy(), y_all.loc[ids[tf]].to_numpy()

    # ONNX vs PyTorch on real serving-path inputs (a few test records)
    from . import serving
    from .data.wfdb_lite import read_record
    from .infer import load_run, predict_logits

    sample = [ECG(signal=read_record(str(ds.root / ds.meta.at[i, "filename_hr"]))[0][:5000].astype(np.float32),
                  fs=500.0, source="ptbxl") for i in ids[tf][:8]]
    xf = np.stack([serving.ecgfounder(e)[0] for e in sample])
    xr = np.stack([serving.scratch(e)[0] for e in sample])
    ref_r = np.mean([predict_logits(m, ck, xr, d) for m, ck, d in (load_run(r, "cpu") for r in runs["resnet"])], 0)
    parity = {"ecgfounder": founder_parity(paths["founder"], runs["founder"], xf),
              "resnet": {"max_abs_diff": float(np.abs(logits[tf]["resnet"][:8] - ref_r).max())}}
    print("parity", parity, flush=True)
    if parity["ecgfounder"]["max_abs_diff"] > 1e-3 or parity["resnet"]["max_abs_diff"] > 1e-3:
        raise SystemExit("ONNX does not match PyTorch")

    scp = pd.read_csv(Path(ds.root) / "scp_statements.csv", index_col=0)
    names = scp["description"].astype(str).to_dict()
    names = {k: v[:1].upper() + v[1:] for k, v in names.items()}
    run_names = {k: [r.name for r in v] for k, v in runs.items()}
    bundles = assemble(out, paths, run_names, {f: logits[f] for f in (vf, tf)}, vf, tf, vy, ty, list(classes), names)
    hp = {"test_macro_auc_served_raw": float(metrics.macro_auc(ty, logits[tf]["resnet"])),
          "test_macro_auc_with_0_5hz_highpass": float(metrics.macro_auc(ty, logits[tf]["resnet_hp"]))}
    report = {"n": {f"fold{f}": int(len(ids[f])) for f in folds}, "parity": parity, "highpass_effect_resnet": hp,
              "bundles": {k: {"test": b["test"], "models": [{x: m[x] for x in ("name", "file", "bytes")} for m in b["models"]]}
                          for k, b in bundles.items()},
              "minutes": round((time.time() - t0) / 60, 1)}
    results.write(out, "bundles_built", report)
    np.savez_compressed(out / "serving_logits.npz", val_ids=np.asarray(ids[vf]), test_ids=np.asarray(ids[tf]),
                        val_y=vy, test_y=ty, classes=np.asarray(classes),
                        **{f"fold{f}_{k}": v for f in folds for k, v in logits[f].items()})
    return report
