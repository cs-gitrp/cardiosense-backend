"""Validate the limb-electrode reversal checks on PTB-XL (500 Hz).

Rule: among P-wave thresholds x (with / without the aVR condition), the one catching the most simulated swaps in
sinus rhythm (mean of the two checked kinds) with at most 0.5% false alarms on all recordings as they are, on 1000
records from training folds 1-8; ties go to fewer false alarms, then the larger threshold. Picking the most
permissive setting at the limit is optimistic, so the test report gives the false-alarm rate with a 95% upper bound;
do not quote 0.5% as a property of the rule. Reported once on test fold 10: false alarms (by rhythm), and the share
of simulated swaps caught. The recordings themselves may hold real, unlabelled swaps, so "false alarms" is an upper
bound on the true false-alarm rate.

**Which pair is named** (added 22 Dec 2026; these rules are fixed before this part was ever run). A reading now names
the two electrodes, so a page can draw them, and a diagram that names the wrong pair is worse than none. For each
simulated swap of a known kind, in sinus rhythm, the naming is counted as exactly one of:
  right      only that kind is named;
  ambiguous  both kinds are named (the signatures are not exclusive: after a right arm/left leg swap, lead I shows
             -III, which is also negative when lead III was upright);
  wrong      only the other kind is named;
  missed     neither (already counted as a miss by the catch rates above).
`wrong` is the number that decides whether a diagram may name a pair at all, and is reported with a 95% upper bound.
A diagram is drawn only when exactly one kind is named; `ambiguous` must say that the pair cannot be told apart.
A candidate tie-break for the ambiguous case - name the kind whose own lead has the more negative P wave - is scored
here too, but it is NOT used in the product unless it names the right kind in at least 90% of ambiguous training-fold
cases and is then confirmed once on fold 10. Until then the product says it cannot tell.

RESULT (22 Dec 2026): the tie-break FAILED and is not used. Training folds: 84.8% right on ambiguous arm swaps (112
cases), 99.2% on right arm / left leg (261). The rule above did not say whether the 90% bar applied to each swap or to
the two pooled - a fault in how it was written, since pooled (94.9%) would have passed. The stricter reading was taken,
because a diagram is drawn per case and showing an arm-swap diagram when a leg wire was wrong misleads the person. Any
future bar here must say "per swap" or "pooled" before the run. Fold 10 agrees (83.0%, 99.0%), so it is not a near miss.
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


SINUS = ("SR", "STACH", "SBRAD", "SARRH")


def _feats(path: str):
    try:
        x = read_record(path)[0][:5000].astype(np.float64)
        out = {"orig": features(x)}
        for k in KINDS:
            out[k] = features(swap(x, k))
        return out
    except Exception as e:  # one unreadable record must not lose the run: count it as not measured
        return {"orig": None, **{k: None for k in KINDS}, "error": repr(e)}


def _wilson_upper(k: int, n: int, z: float = 1.96) -> float | None:
    if n == 0:
        return None
    p = k / n
    return float((p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def _rates(rows: list[dict], t: float, avr: bool, mask=None, catch_mask=None) -> dict:
    """False alarms over the records in mask; catches over those also in catch_mask (sinus rhythm)."""
    idx = [i for i in range(len(rows)) if mask is None or mask[i]]
    ok = [rows[i] for i in idx if rows[i]["orig"] is not None]
    ok_c = [rows[i] for i in idx if rows[i]["orig"] is not None and (catch_mask is None or catch_mask[i])]

    def frac(key, which):
        v = [rules(r[key], t, avr)[which] for r in ok_c if r[key] is not None]
        return float(np.mean(v)) if v else None

    fa = [any(rules(r["orig"], t, avr)) for r in ok]
    return {**_naming(ok_c, t, avr), "n": len(idx), "n_measured": len(ok), "n_for_catches": len(ok_c),
            "false_alarms": float(np.mean(fa)) if fa else None,
            "false_alarms_upper95": _wilson_upper(int(np.sum(fa)), len(fa)),
            "caught_LA-RA": frac("LA-RA", 0), "caught_RA-LL": frac("RA-LL", 1),
            "flagged_LA-LL": float(np.mean([any(rules(r["LA-LL"], t, avr)) for r in ok_c if r["LA-LL"] is not None]))
            if ok_c else None}


def _naming(ok_c: list[dict], t: float, avr: bool) -> dict:
    """How a simulated swap of each known kind gets named (the pre-registered counts in this module's docstring)."""
    out = {}
    for which, kind in enumerate(("LA-RA", "RA-LL")):
        counts = {"right": 0, "ambiguous": 0, "wrong": 0, "missed": 0}
        tie_right = tie_total = 0
        for r in ok_c:
            if r[kind] is None:
                continue
            f = r[kind]
            named = [k for k, on in zip(("LA-RA", "RA-LL"), rules(f, t, avr)) if on]
            if named == [kind]:
                counts["right"] += 1
            elif len(named) == 2:
                counts["ambiguous"] += 1
                tie_total += 1
                # the candidate tie-break: the kind whose own lead carries the more negative P wave
                tie = "LA-RA" if f["I"]["p_mv"] <= f["II"]["p_mv"] else "RA-LL"
                tie_right += tie == kind
            elif named:
                counts["wrong"] += 1
            else:
                counts["missed"] += 1
        n = sum(counts.values())
        out[f"naming_{kind}"] = {
            **{k: (v / n if n else None) for k, v in counts.items()}, "n": n, "counts": counts,
            "wrong_upper95": _wilson_upper(counts["wrong"], n),
            "tie_break_right": (tie_right / tie_total) if tie_total else None, "tie_break_n": tie_total}
    return out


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
    sinus = lambda ids: meta.loc[ids, "scp_codes"].apply(lambda c: any(k in c for k in SINUS)).to_numpy()
    tr_sinus, te_sinus = sinus(train_ids), sinus(test_ids)
    sweep = [{"p_mv": t, "require_avr": avr, **_rates(tr, t, avr, catch_mask=tr_sinus)}
             for avr in (False, True) for t in GRID]
    allowed = [s for s in sweep if s["false_alarms"] is not None and s["false_alarms"] <= MAX_FALSE_ALARMS]
    base = {"dataset": "PTB-XL, 500 Hz records, first 10 s", "rule": "reversal.rules", "train_sweep": sweep,
            "train_errors": sorted({r["error"] for r in tr if "error" in r})[:20]}
    if not allowed:  # keep the evidence, then stop: the rule needs rethinking, not a looser limit
        results.write(Path(out), "lead_reversal", {**base, "chosen": None,
                                                    "verdict": "no setting met the false-alarm limit"})
        raise SystemExit("no setting kept false alarms within the limit; sweep written to lead_reversal.json")
    catch = lambda s: np.mean([s["caught_LA-RA"] or 0, s["caught_RA-LL"] or 0])
    best = max(allowed, key=lambda s: (catch(s), -s["false_alarms"], s["p_mv"]))
    t, avr = best["p_mv"], best["require_avr"]
    codes = meta.loc[test_ids, "scp_codes"]
    groups = {"sinus rhythm (SR, STACH, SBRAD, SARRH)": te_sinus,
              "atrial fibrillation (AFIB)": codes.apply(lambda c: "AFIB" in c).to_numpy()}
    groups["other rhythm"] = ~(groups["sinus rhythm (SR, STACH, SBRAD, SARRH)"] | groups["atrial fibrillation (AFIB)"])
    axis = meta.loc[test_ids, "heart_axis"].fillna("not stated")
    for a in sorted(axis.unique()):
        groups[f"heart axis {a}"] = axis.eq(a).to_numpy()
    flagged = [int(i) for i, r in zip(test_ids, te) if r["orig"] is not None and any(rules(r["orig"], t, avr))]
    report = {
        **base, "chosen": {"p_mv": t, "require_avr": avr},
        "selection": (f"most sinus-rhythm swaps caught with false alarms <= {MAX_FALSE_ALARMS:.1%} on {n_train} fold 1-8 "
                      "records (ties: fewer false alarms, then larger threshold)"),
        "test": _rates(te, t, avr, catch_mask=te_sinus),
        "test_errors": sorted({r["error"] for r in te if "error" in r})[:20],
        "test_by_group": {k: _rates(te, t, avr, m, m) for k, m in groups.items()},
        "test_flagged_records": flagged,
        "test_flagged_scp_codes": {str(i): meta.at[i, "scp_codes"] for i in flagged},
        "test_flagged_electrode_notes": {str(i): str(meta.at[i, "electrodes_problems"]) for i in flagged
                                         if isinstance(meta.at[i, "electrodes_problems"], str)},
    }
    results.write(Path(out), "lead_reversal", report)
    return report
