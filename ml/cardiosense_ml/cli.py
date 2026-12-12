"""Command line: one command per reproducible result.

  python -m cardiosense_ml reproduce-legacy --data <ptb-xl folder> --out results/
  python -m cardiosense_ml describe --data <ptb-xl folder>
"""
from __future__ import annotations

import argparse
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
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
