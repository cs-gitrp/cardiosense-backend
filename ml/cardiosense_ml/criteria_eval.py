"""Validate the textbook criteria (criteria.py) against PTB-XL's cardiologists, folds 10 and 9.

Nothing is chosen here: every threshold is the published one (criteria.py), so fold 9 is reported next to fold 10 as a
second look, not as a tuning set. Each record goes through the served path: the WFDB files are read by io.readers
(as an upload is), resampled as the API does, measured by measure_learned (hybrid, learned boundaries), checked by
quality(), and the rules read the result. Sex and age come from PTB-XL's metadata (an upload supplies them only if
its file does).

Per rule: on the records where the rule was measurable, sensitivity, specificity and PPV against the union of its
mapped PTB-XL statements (criteria.RULE_STATEMENTS; the axis rules use PTB-XL's heart_axis column), with 95%
bootstrap intervals over records (2000 resamples), the number of positives, and coverage (share measurable). Per
statement the same, from criteria.statement_verdicts(). Where GE 12SL measurements (PTB-XL+) can be fetched, the
disagreements are described with them: e.g. how many PTB-XL CRBBB records have a 12SL QRS under 120 ms.
"""
from __future__ import annotations

import glob
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import criteria, results
from .data.ptbxl import PTBXL

REF_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/12sl_features.csv"
N_BOOT = 2000
FOLDS = (10, 9)

# the value each rule mostly turns on, and its published threshold(s): used to describe disagreements
KEY_VALUE = {
    "complete_rbbb": ("qrs_ms", (120,), "QRS_Dur_Global"), "incomplete_rbbb": ("qrs_ms", (110, 120), "QRS_Dur_Global"),
    "complete_lbbb": ("qrs_ms", (120,), "QRS_Dur_Global"), "incomplete_lbbb": ("qrs_ms", (110, 120), "QRS_Dur_Global"),
    "ivcd": ("qrs_ms", (110,), "QRS_Dur_Global"), "lafb": ("qrs_axis_deg", (-45,), "R_AxisFrontal_Global"),
    "lpfb": ("qrs_axis_deg", (90,), "R_AxisFrontal_Global"),
    "left_axis_deviation": ("qrs_axis_deg", (-30,), "R_AxisFrontal_Global"),
    "right_axis_deviation": ("qrs_axis_deg", (90,), "R_AxisFrontal_Global"),
    "first_degree_av_block": ("pr_ms", (200,), "PR_Int_Global"), "short_pr": ("pr_ms", (120,), "PR_Int_Global"),
    "long_qtc": ("qtc_bazett_ms", (450, 460), "QT_IntBazett_Global"),
    "lvh_sokolow_lyon": ("sokolow_lyon_sum_mv", (3.5,), None), "lvh_cornell": ("cornell_sum_mv", (2.0, 2.8), None),
    "lvh_voltage": ("cornell_sum_mv", (2.0, 2.8), None),
}
# per-lead amplitudes compared with GE 12SL (PTB-XL+: R_Amp_<lead>, S_Amp_<lead> in mV, S negative)
AMPLITUDES = [("r_mv", "R_Amp", l) for l in ("aVL", "V5", "V6", "I", "II")] + [("s_mv", "S_Amp", l) for l in ("V1", "V3")]


def _record(args) -> dict:
    """One PTB-XL record through the served path. Returns statuses, statement verdicts and a few values."""
    hea, sex, age = args
    from .delineation.measure_learned import measure_learned
    from .io.readers import read_ecg
    from .measure import quality

    try:
        h = Path(hea)
        ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
        sig, fs = criteria.measurement_signal(ecg)
        m = measure_learned(sig, int(fs))
        q = quality(sig, int(fs))
        c = criteria.read(sig, fs, m, q, sex=sex, age=age)
        vals = {k: (m.get(k) if m.get("ok") else None) for k in ("qrs_ms", "pr_ms", "qrs_axis_deg", "qtc_bazett_ms")}
        for r in c["rules"]:
            if r["rule"] == "lvh_voltage":
                vals["sokolow_lyon_sum_mv"] = r["values"].get("sokolow_lyon_sum_mv")
                vals["cornell_sum_mv"] = r["values"].get("cornell_sum_mv")
        leads = (c["morphology"] or {}).get("leads") or {}
        # 12SL calls a complex with no R wave "QS" (S amplitude 0): compare S only where ours has an R wave too
        amps = {f"{k}_{l}": (None if k == "s_mv" and (leads.get(l) or {}).get("qs") else (leads.get(l) or {}).get(k))
                for k, _, l in AMPLITUDES}
        return {"ok": True, "status": {r["rule"]: r["status"] for r in c["rules"]},
                "statements": criteria.statement_verdicts(c["rules"]), "values": vals, "amps": amps,
                "morph_ok": bool(c["morphology"].get("ok")), "morph_reason": c["morphology"].get("reason"),
                "qrs_source": ((c["morphology"].get("qrs_boundaries") or {}).get("source"))}
    except Exception as e:  # one unreadable record must not lose the run: it counts as not measurable
        return {"ok": False, "error": repr(e)[:120]}


def _ci(stat_fn, y: np.ndarray, x: np.ndarray, rng) -> list[float] | None:
    n = len(y)
    if n == 0:
        return None
    idx = rng.integers(0, n, size=(N_BOOT, n))
    vals = np.array([stat_fn(y[i], x[i]) for i in idx], float)
    vals = vals[np.isfinite(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else None


def _sens(y, x):
    return np.nan if y.sum() == 0 else float((x & y).sum() / y.sum())


def _spec(y, x):
    return np.nan if (~y).sum() == 0 else float((~x & ~y).sum() / (~y).sum())


def _ppv(y, x):
    return np.nan if x.sum() == 0 else float((x & y).sum() / x.sum())


def metrics(truth: np.ndarray, status: np.ndarray, seed: int = 0) -> dict:
    """truth: bool per record; status: criteria status strings. Metrics over the measurable records."""
    truth = np.asarray(truth, bool)
    status = np.asarray(status, object)
    meas = status != criteria.NA
    y, x = truth[meas], status[meas] == criteria.MET
    rng = np.random.default_rng(seed)
    f = lambda v: None if not np.isfinite(v) else round(float(v), 4)
    out = {"n": int(len(truth)), "n_measurable": int(meas.sum()), "coverage": f(meas.mean()) if len(truth) else None,
           "n_positive": int(truth.sum()), "n_positive_measurable": int(y.sum()), "n_met": int(x.sum()),
           "tp": int((x & y).sum()), "fp": int((x & ~y).sum()), "fn": int((~x & y).sum()), "tn": int((~x & ~y).sum())}
    for name, fn in (("sensitivity", _sens), ("specificity", _spec), ("ppv", _ppv)):
        out[name] = f(fn(y, x))
        ci = _ci(fn, y, x, rng) if out[name] is not None else None
        out[name + "_ci95"] = [round(v, 4) for v in ci] if ci else None
    return out


def _truth(meta: pd.DataFrame, codes) -> np.ndarray:
    axis = [c.split(":", 1)[1] for c in codes if c.startswith("axis:")]
    stmts = [c for c in codes if not c.startswith("axis:")]
    t = meta["scp_codes"].apply(lambda d: any(c in d for c in stmts)).to_numpy()
    if axis:
        t = t | meta["heart_axis"].isin(axis).to_numpy()
    return t


def _describe(rule: str, truth: np.ndarray, status: np.ndarray, vals: pd.DataFrame, ref: pd.DataFrame | None) -> dict:
    """Where the rule and the cardiologists disagree: the key value among misses and false alarms, ours and 12SL's."""
    if rule not in KEY_VALUE:
        return {}
    key, thr, ref_col = KEY_VALUE[rule]
    meas = status != criteria.NA
    met = status == criteria.MET
    groups = {"fn": truth & meas & ~met, "fp": ~truth & met, "tp": truth & met}
    out = {"key": key, "thresholds": list(thr)}
    for g, mask in groups.items():
        v = pd.to_numeric(vals.loc[mask, key], errors="coerce").dropna()
        d = {"n": int(mask.sum()), "median": None if v.empty else round(float(v.median()), 2)}
        if key in ("qrs_ms", "pr_ms") and not v.empty:  # within 5 ms of a threshold: two median QRS errors
            d["within_5ms_of_threshold"] = int(sum(((v - t).abs() <= 5).sum() for t in thr))
        if ref is not None and ref_col is not None:
            r = pd.to_numeric(ref.reindex(vals.index[mask])[ref_col], errors="coerce").dropna()
            d["12sl_median"] = None if r.empty else round(float(r.median()), 2)
            d["12sl_n"] = int(len(r))
        out[g] = d
    if ref is not None and ref_col is not None:  # do the cardiologists' positives meet the threshold by 12SL's own value?
        r = pd.to_numeric(ref.reindex(vals.index[truth])[ref_col], errors="coerce").dropna()
        lo = min(thr)
        if rule in ("lafb", "left_axis_deviation"):
            share = (r <= lo).mean()
        elif rule in ("incomplete_rbbb", "incomplete_lbbb"):
            share = ((r >= thr[0]) & (r < thr[1])).mean()
        elif rule == "short_pr":
            share = (r < lo).mean()
        elif rule in ("long_qtc",):
            share = (r >= lo).mean()
        elif rule in ("ivcd", "first_degree_av_block"):
            share = (r > lo).mean()
        else:
            share = (r >= lo).mean()
        out["positives_meeting_threshold_by_12sl"] = None if r.empty else round(float(share), 4)
        out["positives_with_12sl"] = int(len(r))
    return out


def _load_ref() -> pd.DataFrame | None:
    path = Path("/kaggle/temp/12sl_features.csv")
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(REF_URL, headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        cols = ["ecg_id", "QRS_Dur_Global", "PR_Int_Global", "R_AxisFrontal_Global", "QT_IntBazett_Global"]
        cols += [f"{p}_{l}" for _, p, l in AMPLITUDES]
        return pd.read_csv(path, usecols=lambda c: c in cols).set_index("ecg_id")
    except Exception as e:
        print("12SL reference not available:", repr(e)[:120])
        return None


def evaluate_fold(meta: pd.DataFrame, rows: list[dict], ref: pd.DataFrame | None) -> dict:
    ok = [r.get("ok", False) for r in rows]
    rules = [r["rule"] for r in criteria.evaluate({"ok": False}, {})]
    st = {k: np.array([r["status"][k] if r.get("ok") else criteria.NA for r in rows], object) for k in rules}
    vals = pd.DataFrame([r.get("values", {}) if r.get("ok") else {} for r in rows], index=meta.index)
    out_rules = {}
    for k in rules:
        codes = criteria.RULE_STATEMENTS[k]
        if not codes:
            out_rules[k] = {"statements": [], "n": len(rows), "n_met": int((st[k] == criteria.MET).sum()),
                            "n_measurable": int((st[k] != criteria.NA).sum()),
                            "note": "no PTB-XL statement corresponds to this rule"}
            continue
        t = _truth(meta, codes)
        out_rules[k] = {"statements": list(codes), **metrics(t, st[k]), "disagreement": _describe(k, t, st[k], vals, ref)}
    out_st = {}
    for code in criteria.STATEMENT_RULES:
        s = np.array([r["statements"][code] if r.get("ok") else criteria.NA for r in rows], object)
        out_st[code] = {"rules": list(criteria.STATEMENT_RULES[code]), **metrics(_truth(meta, [code]), s)}
    amps = {}
    if ref is not None:
        a = pd.DataFrame([r.get("amps", {}) if r.get("ok") else {} for r in rows], index=meta.index)
        for k, p, l in AMPLITUDES:
            ours = pd.to_numeric(a.get(f"{k}_{l}"), errors="coerce")
            theirs = pd.to_numeric(ref.reindex(meta.index)[f"{p}_{l}"], errors="coerce").abs()
            both = ours.notna() & theirs.notna()
            e = (ours[both] - theirs[both])
            amps[f"{p}_{l}"] = {"n": int(both.sum()), "median_error_mv": round(float(e.median()), 4) if both.any() else None,
                                "median_abs_error_mv": round(float(e.abs().median()), 4) if both.any() else None,
                                "p90_abs_error_mv": round(float(e.abs().quantile(0.9)), 4) if both.any() else None}
    return {"n_records": len(rows), "n_failed": int(len(rows) - sum(ok)),
            "errors": sorted({r["error"] for r in rows if not r.get("ok")})[:20],
            "n_morphology_unavailable": int(sum(1 for r in rows if r.get("ok") and not r["morph_ok"])),
            "morphology_reasons": pd.Series([r["morph_reason"] for r in rows if r.get("ok") and not r["morph_ok"]],
                                            dtype=object).value_counts().head(10).to_dict(),
            "qrs_boundary_source": pd.Series([r.get("qrs_source") for r in rows if r.get("ok")], dtype=object)
            .value_counts().to_dict(),
            "rules": out_rules, "statements": out_st, "amplitudes_vs_12sl": amps}


def _age(v) -> float | None:
    if pd.isna(v):
        return None
    return 90.0 if float(v) >= 300 else float(v)  # PTB-XL stores ages of 90 and over as 300


def run(out: str, workers: int = 4, limit: int | None = None, root: str | None = None,
        ref: pd.DataFrame | None = None, folds=FOLDS) -> dict:
    ds = PTBXL.load(Path(root) if root else Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    ref = ref if ref is not None else (_load_ref() if root is None else None)
    report = {"dataset": "PTB-XL 1.0.3, 500 Hz records", "path": "io.readers.read_ecg -> criteria.measurement_signal "
              "-> measure_learned (hybrid) -> quality -> criteria.read", "thresholds": "published, fixed (criteria.py)",
              "sex_age": "from PTB-XL metadata", "bootstrap": N_BOOT, "folds": {}}
    for fold in folds:
        meta = ds.meta[ds.meta["strat_fold"].eq(fold)]
        meta = meta[[(ds.root / (f + ".hea")).exists() for f in meta["filename_hr"]]] if root else meta
        if limit:
            meta = meta.iloc[:limit]
        args = [(str(ds.root / (meta.at[i, "filename_hr"] + ".hea")),
                 {0: "m", 1: "f"}.get(int(meta.at[i, "sex"])) if pd.notna(meta.at[i, "sex"]) else None,
                 _age(meta.at[i, "age"]))
                for i in meta.index]
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_record, args, chunksize=8))
        report["folds"][str(fold)] = evaluate_fold(meta, rows, ref)
        print(f"fold {fold}: {len(rows)} records, {report['folds'][str(fold)]['n_failed']} failed", flush=True)
    results.write(Path(out), "criteria_validation", report)
    return report
