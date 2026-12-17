"""Builds results/evidence/ from the Kaggle job's outputs (extract.py) and the PTB-XL metadata.

    python -m cardiosense_ml.evidence.build --meta <ptbxl metadata dir> --extract <job output dir> \
        --bundle registry/ptbxl71-combined-v1 [--map] [--out results/evidence]

subgroups.json and failures.json are built on the PC (small); the map needs UMAP and is built in the job (--map).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import labels as L

RESULTS = Path(__file__).resolve().parents[2] / "results" / "evidence"


def bundle_info(bundle_dir: str | Path) -> dict:
    b = json.loads((Path(bundle_dir) / "bundle.json").read_text())
    return {"codes": [s["code"] for s in b["statements"]], "names": {s["code"]: s["name"] for s in b["statements"]},
            "thresholds": {s["code"]: s.get("threshold") for s in b["statements"]}, "bundle": b}


def records(meta_root: str | Path, codes: list[str], ids) -> dict:
    """labels.record_table for the given ecg_ids, in that order (train positives always from all of folds 1-8)."""
    meta, scp = L.load_meta(meta_root)
    full = L.record_table(meta, scp, codes)
    pos = {int(e): i for i, e in enumerate(full["ecg_id"])}
    rows = np.array([pos[int(i)] for i in ids])
    out = {k: (v[rows] if isinstance(v, np.ndarray) and len(v) == len(meta) else v) for k, v in full.items()}
    out["scp"] = scp
    return out


def build_map(meta_root, extract_dir, bundle_dir, out, reducer=None) -> dict:
    from . import mapping

    ex = Path(extract_dir)
    e = np.load(ex / "embeddings.npz")
    info = bundle_info(bundle_dir)
    rec = records(meta_root, info["codes"], e["ecg_id"])
    pr = np.load(ex / "probes.npz") if (ex / "probes.npz").exists() else {}
    probes = {k: pr[k] for k in getattr(pr, "files", [])}
    return mapping.build(e["emb"], rec, info["codes"], info["names"], out, probes=probes, reducer=reducer)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--bundle", default=str(Path(__file__).resolve().parents[2] / "registry" / "ptbxl71-combined-v1"))
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--map", action="store_true", help="also build the map (needs umap-learn)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.map:
        m = build_map(a.meta, a.extract, a.bundle, out / "map")
        print("map:", m["total_bytes"], "bytes")
    from . import failures, subgroups

    s = subgroups.build(a.meta, a.extract, a.bundle, out / "subgroups.json")
    print("subgroups: macro AUC", s["macro"]["all"]["macro_auc"])
    f = failures.build(a.meta, a.extract, a.bundle, out / "failures.json")
    print("failures:", len(f["statements"]), "statements")


if __name__ == "__main__":
    main()
