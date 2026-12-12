"""Validate the limb-electrode reversal checks on PTB-XL (500 Hz).

Rule: among P-wave thresholds x (with / without the aVR condition), the one catching the most simulated swaps
(mean of the two checked kinds) with at most 0.5% false alarms on the recordings as they are, on 1000 records from
training folds 1-8. Reported once on test fold 10: false alarms (by rhythm), and the share
of simulated swaps caught. The recordings themselves may hold real, unlabelled swaps, so "false alarms" is an upper
bound on the true false-alarm rate.
"""
from __future__ import annotations

import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import results
from .data.ptbxl import PTBXL
from .data.wfdb_lite import read_record
from .reversal import features, rules, swap

GRID = [round(t, 3) for t in np.arange(0.0, 0.105, 0.005)]
MAX_FALSE_ALARMS = 0.005
KINDS = ("LA-RA", "RA-LL", "LA-LL")


def _feats(path: str):
    x = read_record(path)[0][:5000].astype(np.float64)
    out = {"orig": features(x)}
    for k in KINDS:
        out[k] = features(swap(x, k))
    return out


def _rates(rows: list[dict], t: float, avr: bool, mask=None) -> dict:
    rows = [r for i, r in enumerate(rows) if mask is None or mask[i]]
    ok = [r for r in rows if r["orig"] is not None]

    def frac(key, which):
        v = [rules(r[key], t, avr)[which] for r in ok if r[key] is not None]
        return float(np.mean(v)) if v else None

    fa = [any(rules(r["orig"], t, avr)) for r in ok]
    return {"n": len(rows), "n_measured": len(ok), "false_alarms": float(np.mean(fa)) if fa else None,
            "caught_LA-RA": frac("LA-RA", 0), "caught_RA-LL": frac("RA-LL", 1),
            "flagged_LA-LL": float(np.mean([any(rules(r["LA-LL"], t, avr)) for r in ok if r["LA-LL"] is not None]))
            if ok else None}


def run(out: str, n_train: int = 1000, workers: int = 4) -> dict:
    ds = PTBXL.load(Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    meta = ds.meta
    train_ids = meta.index[meta["strat_fold"].le(8)].to_numpy()
    train_ids = np.random.default_rng(0).choice(train_ids, n_train, replace=False)
    test_ids = meta.index[meta["strat_fold"].eq(10)].to_numpy()
    path = lambda i: str(ds.root / meta.at[i, "filename_hr"])
    with ProcessPoolExecutor(workers) as pool:
        tr = list(pool.map(_feats, [path(i) for i in train_ids], chunksize=8))
        te = list(pool.map(_feats, [path(i) for i in test_ids], chunksize=8))
    sweep = [{"p_mv": t, "require_avr": avr, **_rates(tr, t, avr)} for avr in (False, True) for t in GRID]
    allowed = [s for s in sweep if s["false_alarms"] is not None and s["false_alarms"] <= MAX_FALSE_ALARMS]
    if not allowed:
        raise RuntimeError("no setting keeps false alarms within the limit; the rule needs rethinking")
    catch = lambda s: np.mean([s["caught_LA-RA"] or 0, s["caught_RA-LL"] or 0])
    best = max(allowed, key=lambda s: (catch(s), -s["p_mv"]))
    t, avr = best["p_mv"], best["require_avr"]
    codes = meta.loc[test_ids, "scp_codes"]
    groups = {"sinus (SR)": codes.apply(lambda c: "SR" in c).to_numpy(),
              "atrial fibrillation (AFIB)": codes.apply(lambda c: "AFIB" in c).to_numpy()}
    groups["other rhythm"] = ~(groups["sinus (SR)"] | groups["atrial fibrillation (AFIB)"])
    axis = meta.loc[test_ids, "heart_axis"].fillna("not stated")
    for a in sorted(axis.unique()):
        groups[f"heart axis {a}"] = axis.eq(a).to_numpy()
    flagged = [int(i) for i, r in zip(test_ids, te) if r["orig"] is not None and any(rules(r["orig"], t, avr))]
    report = {
        "dataset": "PTB-XL 1.0.3, 500 Hz, first 10 s", "rule": "reversal.rules",
        "chosen": {"p_mv": t, "require_avr": avr},
        "selection": (f"most swaps caught with false alarms <= {MAX_FALSE_ALARMS:.1%} on {n_train} fold 1-8 records "
                      "(ties: smaller threshold)"),
        "train_sweep": sweep, "test": _rates(te, t, avr),
        "test_by_group": {k: _rates(te, t, avr, m) for k, m in groups.items()},
        "test_flagged_records": flagged,
        "test_flagged_scp_codes": {str(i): meta.at[i, "scp_codes"] for i in flagged},
        "test_flagged_electrode_notes": {str(i): str(meta.at[i, "electrodes_problems"]) for i in flagged
                                         if isinstance(meta.at[i, "electrodes_problems"], str)},
    }
    results.write(Path(out), "lead_reversal", report)
    return report
