"""python -m cardiosense_ml.clinical --data <folder> --out results/clinical [--jobs 8] [--repeats 10] [--bootstrap 1000]"""
from __future__ import annotations

import argparse

from .lab import run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cardiosense_ml.clinical", description=__doc__)
    ap.add_argument("--data", required=True, help="folder with processed.{cleveland,hungarian,switzerland,va}.data "
                                                  "(downloaded from UCI if empty)")
    ap.add_argument("--out", default="results/clinical")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    run(a.data, a.out, repeats=a.repeats, n_boot=a.bootstrap, n_jobs=a.jobs, seed=a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
