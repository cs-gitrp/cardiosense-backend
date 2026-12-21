"""Evidence by subgroup (feature 30): every statement's fold-10 numbers by sex and by age band.

PRE-REGISTERED 17 Dec 2026, before any reading existed (extract.py's job had not run):

* Data: PTB-XL fold 10, every record read through the served path (extract.py). Probabilities are those of the bundle
  that read the record (combined, or its wander-trained twin when routed), kept for refused readings too, so refusing
  cannot flatter a number; how many were refused is reported per group.
* Groups: all; sex (female, male); age band (<40, 40-59, 60-74, 75+; PTB-XL's "300" = over 89 counts as 75+).
  Records with unknown sex or age are counted and left out of that dimension only.
* Per statement and group: n, positives, AUC with a 95% percentile bootstrap CI (1000 resamples of records within
  the group, seed 0); sensitivity, specificity and PPV at the cut-off of the bundle that read each record (max-F1 on
  fold 9; none for statements with < 10 fold-9 positives), with the four counts. "too_few" when positives or
  negatives < 10 (the plan's "too few examples"): the numbers are still given, with their n.
* Macro AUC per group: mean over statements with >= 10 positives and >= 10 negatives in that group ("own"), with a
  bootstrap CI over the same resamples. For comparisons across a dimension, "common": the statements meeting that
  rule in every group of the dimension, with the female minus male difference (independent bootstraps).
* Calibration curves: per statement group (diagnostic superclass, form, rhythm), all fold-10 record x statement
  pairs pooled, 10 equal-width bins.
* Country: PTB-XL is from one country (Germany), so there is no by-country split here; by-country numbers are the
  external validation (results/external).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..conformal import spoken
from . import labels as L
from . import stats

N_BOOT = 1000
SEED = 0


def load_readings(extract_dir: str | Path) -> tuple[dict, list[dict]]:
    ex = Path(extract_dir)
    r = np.load(ex / "readings.npz")
    side = json.loads((ex / "readings_meta.json").read_text())
    out = {k: r[k] for k in r.files}
    # readings extracted before 19 Dec 2026 hold the calls as fitted; the product's calls also follow conformal.spoken
    out["calls"] = spoken(out["p"], out["calls"])
    return out, side


def bundle_thresholds(bundle_dir: str | Path) -> dict[str, np.ndarray]:
    """{bundle name: cut-offs [statements] (NaN = none)} for every bundle next to bundle_dir."""
    out = {}
    for f in Path(bundle_dir).parent.glob("*/bundle.json"):
        b = json.loads(f.read_text())
        if b.get("task") != "all" or "statements" not in b:
            continue
        out[b["name"]] = np.array([np.nan if s.get("threshold") is None else s["threshold"] for s in b["statements"]])
    return out


def record_thresholds(side: list[dict], thr: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([thr[s["bundle"]] for s in side])


def served_flags(p: np.ndarray, thr: np.ndarray, served: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """The reading's own flags where it gave them (served >= 0), else p >= cut-off (refused readings). Checks that
    the cut-offs reproduce every served flag except float32-storage ties (|p - cut-off| < tol)."""
    mine = np.where(np.isnan(thr), False, p >= np.nan_to_num(thr, nan=2.0))
    ok = served >= 0
    differ = ok & (mine != (served == 1))
    if (np.abs(p - np.nan_to_num(thr, nan=-1.0))[differ] >= tol).any():
        raise RuntimeError("cut-offs do not reproduce the served flags")
    return np.where(ok, served == 1, mine)


def groups(rec: dict) -> dict[str, np.ndarray]:
    sex, band = rec["sex"], rec["age_band"]
    g = {"all": np.ones(len(sex), bool)}
    for s in ("female", "male"):
        g[f"sex:{s}"] = sex == s
    for name, _, _ in L.AGE_BANDS:
        g[f"age:{name}"] = band == name
    return g


DIMENSIONS = {"sex": ["sex:female", "sex:male"], "age": [f"age:{n}" for n, _, _ in L.AGE_BANDS]}


def _own(res: dict) -> np.ndarray:
    return (res["positives"] >= stats.TOO_FEW) & (res["negatives"] >= stats.TOO_FEW) & np.isfinite(res["auc"])


def _macro(res: dict, keep: np.ndarray) -> dict:
    if not keep.any():
        return {"statements": 0, "macro_auc": None, "ci95": [None, None], "boots": np.array([])}
    boots = np.nanmean(res["boots"][:, keep], axis=1) if len(res["boots"]) else np.array([])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan))
    return {"statements": int(keep.sum()), "macro_auc": stats.r4(np.mean(res["auc"][keep])),
            "ci95": [stats.r4(lo), stats.r4(hi)], "boots": boots}


def analyse(y: np.ndarray, p: np.ndarray, thr: np.ndarray, rec: dict, codes: list[str], names: dict,
            answered: np.ndarray, groups_of: dict | None = None, n_boot: int = N_BOOT, seed: int = SEED,
            p_light: np.ndarray | None = None, statement_groups: dict | None = None,
            flagged: np.ndarray | None = None) -> dict:
    """The whole subgroups.json body from aligned arrays (fold-10 records only). flagged: the served flags where
    known (default: p >= cut-off)."""
    gs = groups_of or groups(rec)
    if flagged is None:
        flagged = np.where(np.isnan(thr), False, p >= np.nan_to_num(thr, nan=2.0))
    has_thr = ~np.isnan(thr)
    per_group, light = {}, {}
    for gi, (g, m) in enumerate(gs.items()):
        idx = stats.boot_indices(int(m.sum()), n_boot, seed + gi) if m.sum() else np.empty((0, 0), int)
        per_group[g] = stats.auc_with_ci(y[m], p[m], idx)
        if p_light is not None:
            light[g] = stats.auc_with_ci(y[m], p_light[m], idx)
    out_statements = []
    for j, c in enumerate(codes):
        row = {"code": c, "name": names.get(c, c), "train_positives": int(rec["train_positives"][j]), "groups": {}}
        for g, m in gs.items():
            res = per_group[g]
            pos, neg = int(res["positives"][j]), int(res["negatives"][j])
            cell = {"n": int(m.sum()), "positives": pos, "auc": stats.r4(res["auc"][j]),
                    "auc_ci95": [stats.r4(res["low"][j]), stats.r4(res["high"][j])],
                    "too_few": bool(pos < stats.TOO_FEW or neg < stats.TOO_FEW)}
            mt = m & has_thr[:, j]
            cell["at_cutoff"] = stats.at_cutoff(y[mt, j], flagged[mt, j]) if mt.any() else None
            row["groups"][g] = cell
        out_statements.append(row)

    macro = {}
    for g, m in gs.items():
        mm = _macro(per_group[g], _own(per_group[g]))
        macro[g] = {"n": int(m.sum()), "answered": int(answered[m].sum()), **{k: v for k, v in mm.items() if k != "boots"}}
        if p_light is not None:
            ml = _macro(light[g], _own(per_group[g]))
            macro[g]["light_macro_auc"] = ml["macro_auc"]
            macro[g]["light_ci95"] = ml["ci95"]
    common = {}
    for dim, gnames in DIMENSIONS.items():
        gnames = [g for g in gnames if g in gs]
        if not gnames:
            continue
        keep = np.logical_and.reduce([_own(per_group[g]) for g in gnames])
        by = {g: _macro(per_group[g], keep) for g in gnames}
        common[dim] = {"statements": [codes[j] for j in np.flatnonzero(keep)],
                       "by_group": {g: {"n": int(gs[g].sum()), **{k: v for k, v in b.items() if k != "boots"}}
                                    for g, b in by.items()}}
        if dim == "sex" and len(gnames) == 2 and keep.any() and len(by[gnames[0]]["boots"]):
            d = by["sex:female"]["boots"] - by["sex:male"]["boots"]
            point = by["sex:female"]["macro_auc"] - by["sex:male"]["macro_auc"]
            common[dim]["female_minus_male"] = {"difference": stats.r4(point),
                                                "ci95": [stats.r4(np.percentile(d, 2.5)),
                                                         stats.r4(np.percentile(d, 97.5))],
                                                "n_female": int(gs["sex:female"].sum()),
                                                "n_male": int(gs["sex:male"].sum())}
    calib = {}
    if statement_groups:
        for grp in sorted(set(statement_groups.values())):
            cols = [j for j, c in enumerate(codes) if statement_groups.get(c) == grp]
            calib[grp] = {"statements": [codes[j] for j in cols], "pairs": int(len(y) * len(cols)),
                          "positives": int(y[:, cols].sum()), "bins": stats.reliability(y[:, cols], p[:, cols])}
    return {"groups": {g: {"n": int(m.sum())} for g, m in gs.items()}, "dimensions": DIMENSIONS,
            "statements": out_statements, "macro": macro, "common": common, "calibration": calib}


def build(meta_root, extract_dir, bundle_dir, out: str | Path | None = None, n_boot: int = N_BOOT) -> dict:
    from .build import bundle_info, records

    info = bundle_info(bundle_dir)
    codes = info["codes"]
    r, side = load_readings(extract_dir)
    if list(r["codes"]) != codes:
        raise RuntimeError("readings and bundle disagree on the statements")
    rec = records(meta_root, codes, r["ecg_id"])
    f10 = rec["fold"] == 10
    thr = record_thresholds(side, bundle_thresholds(bundle_dir))
    flagged = served_flags(r["p"], thr, r["flagged"])
    status = np.array([s["status"] for s in side])
    sub = {k: (v[f10] if isinstance(v, np.ndarray) and len(v) == len(f10) else v) for k, v in rec.items()}
    sg = {c: L.statement_group(rec["scp"], c) for c in codes}
    body = analyse(rec["y"][f10], r["p"][f10], thr[f10], sub, codes, info["names"], status[f10] != "refused",
                   n_boot=n_boot, p_light=r["p_light"][f10], statement_groups=sg, flagged=flagged[f10])
    unknown = {"sex": int(sum(s is None for s in sub["sex"])), "age": int(sum(a is None for a in sub["age_band"]))}
    bundles = {}
    for s, k in zip(side, f10):
        if k:
            bundles[s["bundle"]] = bundles.get(s["bundle"], 0) + 1
    report = {
        "dataset": "PTB-XL 1.0.3 fold 10 (official split; patients never seen in training or calibration)",
        "model": "served: ptbxl71-combined, ECGs with baseline wander above 0.40 mV routed to ptbxl71-combined-wander",
        "read_by": bundles, "refused": int((status[f10] == "refused").sum()),
        "n_boot": n_boot, "min_positives": stats.TOO_FEW, "unknown": unknown,
        "country": "PTB-XL is from one country (Germany): no by-country split here; see results/external",
        "preregistration": "ml/cardiosense_ml/evidence/subgroups.py docstring (17 Dec 2026)",
        **body}
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=1))
    return report
