"""Command line: one command per reproducible result.

  python -m cardiosense_ml reproduce-legacy --data <ptb-xl folder> --out results/
  python -m cardiosense_ml describe --data <ptb-xl folder>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import metrics, results
from .data.ptbxl import PTBXL, TASKS


def cmd_describe(args) -> int:
    ds = PTBXL.load(args.data)
    print(f"PTB-XL {ds.version}: {len(ds.meta)} records, {ds.meta.patient_id.nunique()} patients")
    for task in TASKS:
        y, classes = ds.labels(task)
        sp = ds.official_split(y.index)
        print(f"  {task:16s} {len(classes):3d} labels  {len(y):6d} records  "
              f"train/val/test {len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])}")
    yb = ds.legacy_binary()
    sp = ds.legacy_split(yb.index)
    print(f"  legacy binary    {len(yb)} records ({int(yb.sum())} disease), legacy split "
          f"{len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])}")
    return 0


def cmd_reproduce_legacy(args) -> int:
    from .models.legacy import LegacyCNN

    t0 = time.time()
    ds = PTBXL.load(args.data)
    y_all = ds.legacy_binary()
    split = ds.legacy_split(y_all.index)
    test = split["test"]
    y = y_all.loc[test].to_numpy()
    x = ds.signals(test, rate=100, cache=args.cache)
    model = LegacyCNN.load(args.model)
    raw = model.raw(x)
    cal = model.calibrate(raw)

    report_cal = metrics.binary_report(y, cal)
    report_raw = metrics.binary_report(y, raw)
    ci = {k: metrics.bootstrap_ci(fn, y, cal, n=args.bootstrap) for k, fn in {
        "auc": lambda a, b: metrics.binary_report(a, b)["auc"],
        "ece": metrics.ece,
        "brier": lambda a, b: metrics.binary_report(a, b)["brier"],
    }.items()}
    # the website path before the rebuild fed raw mV, not z-scored signals: record what that does
    unnormalised = model.calibrate(np.asarray(model.model.predict(x, batch_size=128, verbose=0)).ravel())

    payload = {
        "task": "legacy binary: NORM-only vs any other diagnostic superclass",
        "model": {"id": "legacy-cnn-v1", "calibration": "Platt (Notebook 09)"},
        "dataset": {"name": "PTB-XL", "version": ds.version, "split": "legacy GroupShuffleSplit seed 42, test",
                    "n": int(len(y)), "positives": int(y.sum())},
        "metrics_calibrated": report_cal,
        "ci95_calibrated": ci,
        "metrics_raw_sigmoid": report_raw,
        "auc_if_not_normalised": float(metrics.binary_report(y, unnormalised)["auc"]),
        "specificity_if_not_normalised": float(metrics.binary_report(y, unnormalised)["specificity"]),
        "claimed": {"auc": 0.9424, "auc_ci": [0.9347, 0.9504], "brier": 0.0943, "ece": 0.034},
        "seconds": round(time.time() - t0, 1),
    }
    path = results.write(args.out, "legacy-cnn-v1_ptbxl-legacy-test", payload)
    print(f"AUC {report_cal['auc']:.4f} (95% CI {ci['auc']['low']:.4f}-{ci['auc']['high']:.4f})  "
          f"ECE {report_cal['ece']:.4f}  Brier {report_cal['brier']:.4f}  n={len(y)}  -> {path}")
    return 0


def cmd_prepare(args) -> int:
    from .data.prepare import prepare

    m = prepare(args.data, args.out, with_500=not args.no_500, workers=args.workers)
    print(json.dumps({k: v for k, v in m.items() if k != "classes"}, indent=1))
    return 1 if m["checksum_failures"] else 0


def cmd_train(args) -> int:
    from .train import TrainConfig, train

    cfg = TrainConfig(task=args.task, arch=args.arch, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, checkpoint=args.checkpoint, tag=args.tag or "", num_workers=args.workers)
    train(cfg, args.cache, args.out)
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import evaluate

    evaluate(args.runs, args.meta, args.out, n_boot=args.bootstrap)
    return 0


def cmd_run_specs(args) -> int:
    from .runner import run_specs

    run_specs(json.loads(Path(args.specs).read_text()), Path(args.cache), Path(args.out), float(args.deadline))
    return 0


def cmd_export(args) -> int:
    from .export import export_onnx

    temps = None
    if args.report:
        cal = json.loads(Path(args.report).read_text())["calibration"]
        chosen = cal["chosen_on_validation"]
        if chosen == "temperature":
            temps = [cal["params"]["temperature"]] * len(json.loads(Path(args.report).read_text())["classes"])
        elif chosen == "temperature_per_label":
            temps = cal["params"]["temperature_per_label"]
    meta = export_onnx(args.runs, args.out, temperatures=temps)
    print(json.dumps({k: v for k, v in meta.items() if k != "classes"}, indent=1))
    return 0


def _sample_windows(folder: Path) -> np.ndarray:
    """Every demo ECG in a folder (WFDB), as model input: [n, T, 12] mV at 100 Hz (T = the shortest record)."""
    from .io.ecg import model_window
    from .io.readers import read_ecg

    xs = []
    for hea in sorted(folder.glob("*.hea")):
        dat = hea.with_suffix(".dat")
        xs.append(model_window(read_ecg({hea.name: hea.read_bytes(), dat.name: dat.read_bytes()}))[0])
    if not xs:
        raise SystemExit(f"no WFDB records in {folder}")
    n = min(len(x) for x in xs)
    return np.stack([x[:n] for x in xs])


def cmd_bundle(args) -> int:
    from .diagnose import SUPERCLASS_NAMES, make_bundle

    names = dict(SUPERCLASS_NAMES)
    if args.statements:
        import pandas as pd

        names.update(pd.read_csv(args.statements, index_col=0)["description"].astype(str).to_dict())
    b = make_bundle(args.runs, args.out, name=args.name, version=args.version, names=names,
                    calibration=args.calibration, parity_x=_sample_windows(Path(args.parity)), notes=args.notes,
                    limitations=args.limitation)
    print(json.dumps({k: b[k] for k in ("name", "version", "task", "test", "parity", "model_bytes")}, indent=1))
    return 0


def cmd_conformal(args) -> int:
    from .conformal import sweep

    rep = sweep(args.runs, args.out)
    for r in rep["rows"]:
        print(f"alpha {r['alpha']:<5} {r['statement']:<6} unsure {r['unsure_rate']:.3f}  coverage +{r['coverage_pos']} "
              f"-{r['coverage_neg']:.3f}  decided acc {r['decided_accuracy']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cardiosense_ml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe", help="print tasks, label counts and split sizes")
    d.add_argument("--data", required=True)
    d.set_defaults(fn=cmd_describe)
    r = sub.add_parser("reproduce-legacy", help="rebuild the original ECG branch's test numbers")
    r.add_argument("--data", required=True)
    r.add_argument("--out", default="results")
    r.add_argument("--model", default=None, help="path to ecg_model.keras (default: registry)")
    r.add_argument("--cache", default=None)
    r.add_argument("--bootstrap", type=int, default=1000)
    r.set_defaults(fn=cmd_reproduce_legacy)
    p = sub.add_parser("prepare-ptbxl", help="verify PTB-XL and write model-ready arrays")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-500", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_prepare)
    t = sub.add_parser("train", help="train one model on one task from the prepared arrays")
    t.add_argument("--cache", required=True)
    t.add_argument("--out", default="results")
    t.add_argument("--task", default="superdiagnostic")
    t.add_argument("--arch", default="xresnet1d101")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-2)
    t.add_argument("--checkpoint", default=None)
    t.add_argument("--tag", default="")
    t.add_argument("--workers", type=int, default=2)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("evaluate", help="ensembles, calibration, CIs, subgroups and figures from runs")
    e.add_argument("--runs", required=True)
    e.add_argument("--meta", required=True)
    e.add_argument("--out", default="results")
    e.add_argument("--bootstrap", type=int, default=1000)
    e.set_defaults(fn=cmd_evaluate)
    w = sub.add_parser("run-specs", help="(internal) train a list of specs on one GPU")
    w.add_argument("--specs", required=True)
    w.add_argument("--cache", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--deadline", required=True)
    w.set_defaults(fn=cmd_run_specs)
    x = sub.add_parser("export-onnx", help="export runs (an ensemble) to one browser-ready ONNX file")
    x.add_argument("--runs", nargs="+", required=True, help="run folders holding model.pt")
    x.add_argument("--report", default=None, help="evaluation JSON whose chosen calibration is baked in")
    x.add_argument("--out", required=True)
    x.set_defaults(fn=cmd_export)
    b = sub.add_parser("make-bundle", help="export runs as a served model bundle (ONNX + cut-offs + test numbers)")
    b.add_argument("--runs", nargs="+", required=True, help="run folders holding model.pt and predictions.npz")
    b.add_argument("--out", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--version", required=True)
    b.add_argument("--calibration", default="temperature_per_label",
                   choices=["none", "temperature", "temperature_per_label"])
    b.add_argument("--statements", default=None, help="PTB-XL scp_statements.csv, for plain statement names")
    b.add_argument("--parity", required=True, help="folder of WFDB records to check ONNX against PyTorch on")
    b.add_argument("--notes", default="")
    b.add_argument("--limitation", action="append", default=[], help="shown with every reading; repeatable")
    b.set_defaults(fn=cmd_bundle)
    c = sub.add_parser("conformal-report", help="can't-tell rates and coverage per statement across alphas")
    c.add_argument("--runs", nargs="+", required=True, help="run folders holding predictions.npz")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_conformal)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
