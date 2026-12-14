"""Evaluate classical, learned and hybrid measurements: PTB-XL folds 9/10 vs 12SL and Uni-G, and LUDB vs cardiologists.

PTB-XL protocol = measure_eval.py: the product functions run end to end on the raw 500 Hz records; error = ours - reference
over records where both have a value; tolerances PR 20, QRS 10, QT 20 ms. Also reported: the share within tolerance
counting a missing value of ours as a miss ("within_tolerance_all"), and 95% bootstrap intervals.
The hybrid thresholds are chosen on fold 9 only; fold 10 is read once with the chosen rule.
"""
from __future__ import annotations

import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import plots, results
from ..measure import measure
from . import BOUNDARIES
from .beat import prepare
from .measure_learned import MODEL, classical_boundaries, combine, delineate, model_card, onnx_runner

KEYS = ("pr_ms", "qrs_ms", "qt_ms")
TOL = {"heart_rate_bpm": 5, "pr_ms": 20, "qrs_ms": 10, "qt_ms": 20, "qrs_axis_deg": 15}
REF_12SL = {"heart_rate_bpm": "HR", "pr_ms": "PR_Int_Global", "qrs_ms": "QRS_Dur_Global", "qt_ms": "QT_Int_Global",
            "qrs_axis_deg": "R_AxisFrontal_Global"}
REF_UNIG = {"heart_rate_bpm": "HR", "pr_ms": "PR_Int_Global", "qrs_ms": "QRS_Dur_Global", "qt_ms": "QT_Int_Global",
            "qrs_axis_deg": "QRS_AxisFront_Global"}
METHODS = ("classical", "learned", "hybrid")
DEMOS = {172: "ptbxl00172_crbbb", 1014: "ptbxl01014_ami"}
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)


# ------------------------------------------------------------------------------------------------ per record
def run_record(sig: np.ndarray, fs: int = 500, model_path: str | None = None) -> dict:
    """Everything needed to rebuild classical, learned and any hybrid result for one ECG with combine()."""
    classical = measure(sig, fs)
    out = {"classical": classical, "prep": None, "d": None}
    if not classical.get("ok"):
        return out
    try:  # as in the product: if the model fails, the classical values stand
        prep = prepare(sig, fs)
        if prep["ok"]:
            d = delineate(prep["beat"], onnx_runner(model_path or MODEL))
            d.pop("seg", None)
            out.update(prep={"beat": prep["beat"].astype(np.float16)}, d=d)
    except Exception as e:
        out["model_error"] = repr(e)[:120]
    return out


def _from_path(args):
    path, model_path = args
    from ..data.wfdb_lite import read_record

    try:
        return run_record(read_record(path)[0], 500, model_path)
    except Exception as e:
        return {"classical": {"ok": False, "reason": repr(e)[:80]}, "prep": None, "d": None}


def method_values(rec: dict, method: str, thresholds: dict | None = None) -> dict:
    c = rec["classical"]
    if not c.get("ok"):
        return {}
    if method == "classical":
        return c
    prep = None if rec["prep"] is None else {"beat": rec["prep"]["beat"].astype(np.float32)}
    return combine(c, prep, rec["d"], method, thresholds, reason=None if rec["d"] else "no median beat")


# ------------------------------------------------------------------------------------------------ statistics
def errors(pred: pd.DataFrame, ref: pd.DataFrame, cols: dict, keys=KEYS, boot: int = 0, seed: int = 0) -> dict:
    out = {}
    rng = np.random.default_rng(seed)
    for k in keys:
        e = pred[k].astype(float) - ref[cols[k]].astype(float)
        if k == "qrs_axis_deg":
            e = (e + 180) % 360 - 180
        n_ref = int(ref[cols[k]].notna().sum())
        e = e.dropna()
        within = (e.abs() <= TOL[k])
        row = {"n": int(len(e)), "n_reference": n_ref, "median_abs_error": float(e.abs().median()),
               "mean_error": float(e.mean()), "sd": float(e.std()), "within_tolerance": float(within.mean()),
               "within_tolerance_all": float(within.sum() / max(n_ref, 1)), "tolerance": TOL[k],
               "p95_abs_error": float(e.abs().quantile(0.95))}
        if boot and len(e):
            a = e.abs().to_numpy()
            idx = rng.integers(0, len(a), (boot, len(a)))
            row["median_abs_error_ci95"] = [float(x) for x in np.percentile(np.median(a[idx], axis=1), [2.5, 97.5])]
            row["within_tolerance_ci95"] = [float(x) for x in np.percentile((a[idx] <= TOL[k]).mean(axis=1), [2.5, 97.5])]
        out[k] = row
    return out


def paired(preds: dict, ref: pd.DataFrame, cols: dict, keys=KEYS, boot: int = 2000, seed: int = 0) -> dict:
    """Every method on the same records (reference and all methods have a value), with paired bootstrap
    differences, so a method that skips hard records cannot look better for it."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in keys:
        err = {m: (preds[m][k].astype(float) - ref[cols[k]].astype(float)) for m in preds}
        if k == "qrs_axis_deg":
            err = {m: (e + 180) % 360 - 180 for m, e in err.items()}
        common = pd.concat(err, axis=1).dropna()
        row = {"n_common": int(len(common)), "n_reference": int(ref[cols[k]].notna().sum()), "tolerance": TOL[k]}
        a = {m: common[m].abs().to_numpy() for m in preds}
        for m in preds:
            row[m] = {"median_abs_error": float(np.median(a[m])) if len(common) else None,
                      "within_tolerance": float((a[m] <= TOL[k]).mean()) if len(common) else None}
        if boot and len(common):
            idx = rng.integers(0, len(common), (boot, len(common)))
            diffs = {}
            ms = list(preds)
            for i, m1 in enumerate(ms):
                for m2 in ms[i + 1:]:
                    dm = np.median(a[m2][idx], axis=1) - np.median(a[m1][idx], axis=1)
                    dw = (a[m2][idx] <= TOL[k]).mean(axis=1) - (a[m1][idx] <= TOL[k]).mean(axis=1)
                    diffs[f"{m2}_minus_{m1}"] = {
                        "median_abs_error_ci95": [float(x) for x in np.percentile(dm, [2.5, 97.5])],
                        "within_tolerance_ci95": [float(x) for x in np.percentile(dw, [2.5, 97.5])]}
            row["paired_differences"] = diffs
        out[k] = row
    return out


def score(err: dict, k: str) -> float:
    """Selection score for one interval (lower is better); a missing value counts as a miss."""
    mae = err[k]["median_abs_error"]
    return (mae / TOL[k] if np.isfinite(mae) else 10.0) + (1 - err[k]["within_tolerance_all"])


def frame(recs: list[dict], ids, method: str, thresholds: dict | None = None) -> pd.DataFrame:
    rows = []
    for r in recs:
        m = method_values(r, method, thresholds)
        rows.append({k: (m.get(k) if m.get(k) is not None else np.nan) for k in (*KEYS, "heart_rate_bpm", "qrs_axis_deg")})
    return pd.DataFrame(rows, index=pd.Index(ids, name="ecg_id")).astype(float)


def choose_thresholds(recs9: list[dict], ids9, ref9: pd.DataFrame) -> tuple[dict, list]:
    """Per interval, the uncertainty threshold (ms) above which the classical value is used; fold 9 only."""
    unc = pd.DataFrame([r["d"] and _unc(r) or {k: np.nan for k in KEYS} for r in recs9], index=ids9)
    grid = []
    chosen = {}
    for k in KEYS:
        # 0 = always classical, inf = always learned, in between: classical for the most uncertain share
        cands = [0.0] + sorted({float(np.nanquantile(unc[k], q)) for q in QUANTILES}) + [float("inf")]
        best = None
        for t in cands:
            pred = frame(recs9, ids9, "hybrid", {kk: (t if kk == k else float("inf")) for kk in KEYS})
            s = score(errors(pred, ref9, REF_12SL, (k,)), k)
            grid.append({"interval": k, "threshold_ms": _f(t), "score": s,
                         "share_classical": float((unc[k] > t).mean())})
            if best is None or s < best[1] - 1e-12:
                best = (t, s)
        chosen[k] = best[0]
    return chosen, grid


def _unc(r):
    from .measure_learned import learned_intervals

    return learned_intervals(r["d"])[1]


# ------------------------------------------------------------------------------------------------ PTB-XL job
def run_ptbxl(data_dir: str | Path, out: str | Path, workers: int = 4, limit: int | None = None) -> dict:
    from ..data.ptbxl import PTBXL

    out = Path(out)
    ds = PTBXL.load(Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    sl = pd.read_csv(Path(data_dir) / "12sl_global.csv").set_index("ecg_id")
    ug = pd.read_csv(Path(data_dir) / "unig_global.csv").set_index("ecg_id")
    sl["HR"] = 60000.0 / sl["RR_Mean_Global"]
    ug["HR"] = 60000.0 / ug["RR_Mean_Global"]
    ids = {f: [i for i in sl.index if i in ds.meta.index and ds.meta.at[i, "strat_fold"] == f] for f in (9, 10)}
    if limit:
        ids = {f: v[:limit] + [d for d in DEMOS if d in v and d not in v[:limit]] for f, v in ids.items()}
    recs = {}
    with ProcessPoolExecutor(workers) as pool:
        for f in (9, 10):
            paths = [(str(ds.root / ds.meta.at[i, "filename_hr"]), str(MODEL)) for i in ids[f]]
            recs[f] = list(pool.map(_from_path, paths, chunksize=16))
            print(f"fold {f}: {len(recs[f])} records", flush=True)
    thr, grid = choose_thresholds(recs[9], ids[9], sl.loc[ids[9]])
    print("hybrid thresholds (fold 9):", thr, flush=True)
    report = {}
    per_record = []
    for f in (9, 10):
        preds = {m: frame(recs[f], ids[f], m, thr if m == "hybrid" else None) for m in METHODS}
        boot = 2000 if f == 10 else 0
        report[f"fold{f}"] = {
            ref_name: {m: errors(preds[m], ref.loc[ids[f]].reindex(ids[f]), cols, (*KEYS, "heart_rate_bpm", "qrs_axis_deg"), boot)
                       for m in METHODS}
            for ref_name, ref, cols in (("12SL", sl, REF_12SL), ("Uni-G", ug.reindex(sl.index), REF_UNIG))}
        unc = pd.DataFrame([_unc(r) if r["d"] else {k: np.nan for k in KEYS} for r in recs[f]], index=ids[f])
        src = pd.DataFrame([(method_values(r, "hybrid", thr).get("delineation") or {}).get("source", {}) for r in recs[f]], index=ids[f])
        report[f"fold{f}"]["hybrid_share_classical"] = {k: float((src.get(k) == "classical").mean()) for k in KEYS}
        # the targets are read here: same records for every method, plus within-tolerance over all records above
        report[f"fold{f}"]["paired_12SL"] = paired(preds, sl.loc[ids[f]].reindex(ids[f]), REF_12SL,
                                                   (*KEYS, "heart_rate_bpm", "qrs_axis_deg"), 2000 if f == 10 else 0)
        report[f"fold{f}"]["model_errors"] = int(sum(1 for r in recs[f] if "model_error" in r))
        if "P_Found_Global" in sl.columns:  # the "P waves present" output against 12SL's own P detection
            pp = pd.Series([r["d"]["p_present"] if r["d"] else np.nan for r in recs[f]], index=ids[f])
            ref_p = sl.loc[ids[f], "P_Found_Global"].reindex(ids[f])
            ok = pp.notna() & ref_p.notna()
            said, truth = (pp[ok] >= 0.5), (ref_p[ok] > 0)
            report[f"fold{f}"]["p_waves_vs_12sl"] = {
                "n": int(ok.sum()), "agreement": float((said == truth).mean()) if ok.any() else None,
                "model_no_p_when_12sl_found_p": int((~said & truth).sum()),
                "model_p_when_12sl_found_none": int((said & ~truth).sum())}
        for i in ids[f]:
            row = {"ecg_id": int(i), "fold": f}
            for m in METHODS:
                row.update({f"{m}_{k}": preds[m].at[i, k] for k in (*KEYS, "qrs_axis_deg")})
            row.update({f"unc_{k}": unc.at[i, k] for k in KEYS})
            row.update({f"12sl_{k}": sl.at[i, REF_12SL[k]] for k in KEYS})
            row.update({f"unig_{k}": ug.at[i, REF_UNIG[k]] if i in ug.index else np.nan for k in KEYS})
            per_record.append(row)
    pr = pd.DataFrame(per_record)
    out.mkdir(parents=True, exist_ok=True)
    pr.to_csv(out / "per_record_fold9_fold10.csv", index=False)
    demos = {}
    for i, name in DEMOS.items():
        if i in ids[10]:
            r = recs[10][ids[10].index(i)]
            demos[name] = {m: {k: _f(method_values(r, m, thr if m == "hybrid" else None).get(k)) for k in (*KEYS, "qrs_axis_deg")} for m in METHODS}
            demos[name]["12SL"] = {k: _f(sl.at[i, REF_12SL[k]]) for k in KEYS}
            demos[name]["Uni-G"] = {k: _f(ug.at[i, REF_UNIG[k]]) if i in ug.index else None for k in KEYS}
    failures = {m: int(sum(1 for r in recs[10] if not method_values(r, m, thr).get("ok"))) for m in METHODS}
    payload = {"reference": "GE 12SL (training target) and Uni-G global intervals, PTB-XL+ 1.0.1",
               "protocol": "as measure_eval.py; tolerances " + json.dumps({k: TOL[k] for k in KEYS}),
               "model": model_card().get("version"),
               # null = never fall back (always the learned value); 0 = always the classical value
               "hybrid_thresholds_ms": {k: _f(v) for k, v in thr.items()}, "hybrid_grid_fold9": grid,
               "n": {f"fold{f}": len(ids[f]) for f in (9, 10)}, "failures_fold10": failures,
               "demo_records": demos, **report}
    results.write(out, "delineation_vs_12sl", payload)
    bland_altman(pr[pr.fold == 10], out / "figures")
    return payload


def _f(v):
    return None if v is None or not np.isfinite(v) else float(v)


# ------------------------------------------------------------------------------------------------ LUDB
def run_ludb(root: str | Path, out: str | Path, model_path: str | Path = MODEL, thresholds: dict | None = None) -> dict:
    from .ludb import read_signal, read_waves, record_reference

    root = Path(root)
    data = root / "data" if (root / "data").exists() else root
    rows = []
    for rec in sorted(int(p.stem) for p in data.glob("*.hea")):
        base = data / str(rec)
        sig = read_signal(base)
        r = run_record(sig, 500, str(model_path))
        p = prepare(sig, 500)
        ref = record_reference(read_waves(base), p["r"], len(sig)) if p["ok"] else {}
        cb = classical_boundaries(sig, 500)
        row = {"record": rec}
        row.update({f"ref_{k}": v for k, v in ref.items()})
        row.update({f"classical_{k}": cb[k] for k in BOUNDARIES})
        if r["d"]:
            row.update({f"learned_{k}": (r["d"]["pos"][k] - 250) * 2.0 for k in BOUNDARIES})
            row["p_present"] = r["d"]["p_present"]
        for m in METHODS:
            v = method_values(r, m, thresholds)
            row.update({f"{m}_{k}": (v.get(k) if v.get(k) is not None else np.nan) for k in KEYS})
        rows.append(row)
    df = pd.DataFrame(rows).set_index("record")
    for suffix in ("", "_med"):
        df[f"ref{suffix}_pr_ms"] = df[f"ref_qrs_on{suffix}"] - df[f"ref_p_on{suffix}"]
        df[f"ref{suffix}_qrs_ms"] = df[f"ref_qrs_off{suffix}"] - df[f"ref_qrs_on{suffix}"]
        df[f"ref{suffix}_qt_ms"] = df[f"ref_t_off{suffix}"] - df[f"ref_qrs_on{suffix}"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ludb_per_record.csv")
    summ = {}
    for suffix, name in (("", "global (earliest onset / latest offset over leads)"), ("_med", "median lead")):
        b = {}
        for m in ("classical", "learned"):
            b[m] = {k: _stats(df[f"{m}_{k}"] - df[f"ref_{k}{suffix}"], 10 if k != "t_off" else 20) for k in BOUNDARIES}
        iv = {m: {k: _stats(df[f"{m}_{k}"] - df[f"ref{suffix}_{k}"], TOL[k]) for k in KEYS} for m in METHODS}
        summ[name] = {"boundaries_ms_from_r": b, "intervals": iv}
    payload = {"dataset": "LUDB 1.0.1 (200 records, 500 Hz, cardiologist-annotated per lead); never used for training "
                          "or tuning", "units_note": "signals read as (raw - baseline)/1000 mV; see delineation/ludb.py",
               "n_records": int(len(df)), "n_with_reference": {k: int(df[f"ref_{k}"].notna().sum()) for k in BOUNDARIES},
               "hybrid_thresholds_ms": thresholds, "cse_2sd_limits_ms": {"p_on": 10.2, "qrs_on": 6.5, "qrs_off": 11.6,
                                                                       "t_off": 30.6},
               **summ}
    results.write(out, "delineation_vs_ludb", payload)
    ludb_figure(df, out / "figures")
    return payload


def _stats(e: pd.Series, tol: float) -> dict:
    e = e.dropna()
    if not len(e):
        return {"n": 0}
    return {"n": int(len(e)), "mean_error": float(e.mean()), "sd": float(e.std()),
            "median_abs_error": float(e.abs().median()), "within_tolerance": float((e.abs() <= tol).mean()),
            "tolerance": tol}


# ------------------------------------------------------------------------------------------------ figures
def bland_altman(pr: pd.DataFrame, out: Path, ref: str = "12sl") -> Path:
    import matplotlib.pyplot as plt

    names = {"pr_ms": "PR", "qrs_ms": "QRS", "qt_ms": "QT"}
    fig, axes = plt.subplots(3, 3, figsize=(12, 9.5), sharey="row")
    for i, k in enumerate(KEYS):
        for j, m in enumerate(METHODS):
            ax = axes[i, j]
            a, b = pr[f"{m}_{k}"].to_numpy(float), pr[f"{ref}_{k}"].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            e = a[ok] - b[ok]
            ax.scatter((a[ok] + b[ok]) / 2, e, s=2, alpha=0.3, color=f"C{j}")
            if len(e):
                md, sd = e.mean(), e.std()
                for yv, ls in ((md, "-"), (md - 1.96 * sd, "--"), (md + 1.96 * sd, "--")):
                    ax.axhline(yv, ls=ls, lw=0.8, color="0.3")
                ax.set_title(f"{names[k]}, {m}: median |e| {np.median(np.abs(e)):.0f} ms, "
                             f"{np.mean(np.abs(e) <= TOL[k]) * 100:.0f}% within {TOL[k]} (n={len(e)})", fontsize=8)
            ax.set(xlabel="mean of the two (ms)", ylabel=f"ours - 12SL (ms)" if j == 0 else "")
            ax.set_ylim(-150 if k != "qt_ms" else -250, 150 if k != "qt_ms" else 250)
    fig.suptitle("Bland-Altman vs GE 12SL, PTB-XL fold 10: classical, learned, hybrid")
    fig.tight_layout()
    return plots._save(fig, out, "bland_altman_methods")


def ludb_figure(df: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, suffix, title in ((axes[0], "", "global: earliest onset / latest offset"), (axes[1], "_med", "median lead")):
        data, pos, labels = [], [], []
        for i, k in enumerate(BOUNDARIES):
            for j, m in enumerate(("classical", "learned")):
                e = (df[f"{m}_{k}"] - df[f"ref_{k}{suffix}"]).dropna()
                data.append(e.to_numpy())
                pos.append(i * 3 + j)
            labels.append(k.replace("_", " "))
        bp = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True)
        for n, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("C0" if n % 2 == 0 else "C1")
            patch.set_alpha(0.6)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks([i * 3 + 0.5 for i in range(len(BOUNDARIES))], labels)
        ax.set(ylabel="method - cardiologists (ms)", title=f"LUDB, {title}")
    axes[0].legend([bp["boxes"][0], bp["boxes"][1]], ["classical", "learned"], fontsize=8)
    fig.tight_layout()
    return plots._save(fig, out, "ludb_boundary_errors")


def demo_figure(samples_dir: str | Path, out: Path, model_path: str | Path = MODEL, thresholds: dict | None = None,
                ref: dict | None = None) -> Path:
    """The two demo records the classical method got wrong: median beat, classical vs learned boundaries."""
    import matplotlib.pyplot as plt

    from ..data.wfdb_lite import read_record
    from ..measure import LEADS
    from .measure_learned import measure_learned

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, name in zip(axes, DEMOS.values()):
        sig = read_record(Path(samples_dir) / name)[0]
        p = prepare(sig, 500)
        t = (np.arange(p["beat"].shape[0]) - 250) * 2.0
        for j, lead in enumerate(("II", "V1", "V5")):
            ax.plot(t, p["beat"][:, LEADS.index(lead)] - 1.6 * j, lw=0.9, color="0.2")
            ax.text(t[0] + 5, -1.6 * j + 0.3, lead, fontsize=8)
        cb = classical_boundaries(sig, 500)
        lm = measure_learned(sig, 500, "hybrid", runner=onnx_runner(model_path), thresholds=thresholds)
        lb = lm["delineation"]["boundaries_ms_from_r"]
        for k in BOUNDARIES:
            if np.isfinite(cb[k]):
                ax.axvline(cb[k], color="C3", ls="--", lw=1)
            ax.axvline(lb[k], color="C2", lw=1.2)
        c = measure(sig, 500)
        txt = (f"classical: QRS {c['qrs_ms']:.0f}, QT {c['qt_ms']:.0f}, PR {c['pr_ms']:.0f} ms\n"
               f"learned:   QRS {lm['delineation']['learned_ms']['qrs_ms']:.0f}, QT {lm['delineation']['learned_ms']['qt_ms']:.0f}, "
               f"PR {(lm['delineation']['learned_ms']['pr_ms'] or float('nan')):.0f} ms")
        if ref and name in ref:
            r = ref[name]
            txt += f"\n12SL:      QRS {r['qrs_ms']:.0f}, QT {r['qt_ms']:.0f}, PR {r['pr_ms']:.0f} ms"
        ax.text(0.99, 0.02, txt.replace("nan", "-"), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                family="monospace", bbox=dict(fc="white", ec="0.8"))
        ax.set(title=name, xlabel="ms from R", yticks=[])
        ax.grid(False)
    axes[0].plot([], [], color="C3", ls="--", label="classical")
    axes[0].plot([], [], color="C2", label="learned")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return plots._save(fig, out, "demo_records_fixed")
