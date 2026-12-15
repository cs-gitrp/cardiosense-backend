"""Three small external checks of the served product (14 Dec 2026), run locally on CPU.

code_test  CODE-test (Brazil, Zenodo 3765780, CC BY 4.0): 827 ECGs at 400 Hz, gold standard from cardiologists for
           6 statements. Each ECG goes through the product reader and the Registry. AUC per statement, and the
           "likely" calls scored like a reader (sensitivity, PPV, F1) next to the dataset's own cardiologists,
           residents and students.
cinc2011   PhysioNet/CinC 2011 set A (ODC-By): 12-lead recordings judged acceptable or unacceptable for
           interpretation. Does the product decline the unacceptable ones and answer the acceptable ones?
isp        ISP delineation (Zenodo 14679837, CC BY-ND 4.0): 475 ECGs (1000 Hz) whose P/QRS/T boundaries two
           cardiologists marked. Classical and learned intervals against them, on the same records.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

CODE_ORDER = ["I", "II", "III", "aVL", "aVF", "aVR", "V1", "V2", "V3", "V4", "V5", "V6"]  # README order
CODE_LABELS = {"1dAVb": "1AVB", "RBBB": "CRBBB", "LBBB": "CLBBB", "SB": "SBRAD", "AF": "AFIB", "ST": "STACH"}


def _registry(bundle_dirs):
    from .diagnose import Registry

    return Registry([Path(b) for b in bundle_dirs])


def code_test(root: str | Path, bundle_dirs: list, n_boot: int = 500, save: str | Path | None = None) -> dict:
    import h5py
    import pandas as pd

    from . import metrics
    from .io.ecg import build

    root = Path(root)
    x = h5py.File(root / "ecg_tracings.hdf5", "r")["tracings"]
    gold = pd.read_csv(root / "annotations" / "gold_standard.csv")
    reg = _registry(bundle_dirs)
    codes = list(CODE_LABELS.values())
    classes = [s["code"] for s in reg.primary.bundle["statements"]]
    rows = []
    for i in range(x.shape[0]):
        sig = np.asarray(x[i], np.float64)
        nz = np.flatnonzero(np.abs(sig).sum(1) > 0)
        sig = sig[nz[0]: nz[-1] + 1] if len(nz) else sig
        try:
            ecg = build({name: sig[:, j] for j, name in enumerate(CODE_ORDER)}, 400.0, "code-test", units="mV")
            m = reg.pick(ecg)
            p, _ = m.probabilities(ecg)
            r = m(ecg)
            calls = {s["code"]: s["call"] for s in r["statements"]}
            rows.append({"p": [float(p[classes.index(c)]) for c in codes], "p_all": p.astype(np.float32),
                         "calls": [calls.get(c) for c in codes],
                         "status": r["status"], "bundle": m.bundle["name"], "seconds": ecg.seconds})
        except Exception as e:
            rows.append({"error": f"{type(e).__name__}: {str(e)[:60]}"})
    ok = [k for k, r in enumerate(rows) if "p" in r]
    y = gold[list(CODE_LABELS)].to_numpy()[ok]
    p = np.array([rows[k]["p"] for k in ok])
    likely = np.array([[c == "likely" for c in rows[k]["calls"]] for k in ok])
    answered = np.array([rows[k]["status"] != "refused" for k in ok])

    def reader(pred, truth):
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        sens = tp / (tp + fn) if tp + fn else None
        ppv = tp / (tp + fp) if tp + fp else None
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        return {"sensitivity": sens, "ppv": ppv, "f1": f1}

    per = {}
    for k, (src, code) in enumerate(CODE_LABELS.items()):
        yk = y[:, k].astype(bool)
        per[code] = {"positives": int(yk.sum()), "auc": float(metrics.binary_report(yk, p[:, k])["auc"]),
                     "auc_ci95": metrics.bootstrap_ci(lambda a, b: metrics.binary_report(a, b)["auc"], yk, p[:, k], n=n_boot),
                     "cardiosense_likely": reader(likely[:, k] & answered, yk)}
        for who in ("cardiologist1", "cardiologist2", "cardiology_residents", "emergency_residents", "medical_students", "dnn"):
            f = root / "annotations" / f"{who}.csv"
            if f.exists():
                other = pd.read_csv(f)[src].to_numpy()[ok].astype(bool)
                per[code][who] = reader(other, yk)
    if save:  # per-record probabilities (all 71 statements) and the bundle that read each record, for later analysis
        np.savez_compressed(save, p_all=np.stack([rows[k]["p_all"] for k in ok]), y=y, codes=np.array(codes),
                            bundle=np.array([rows[k]["bundle"] for k in ok]), classes=np.array(classes))
    return {"dataset": "CODE-test (Zenodo 3765780)", "n": int(len(rows)), "n_read": len(ok),
            "errors": sorted({r["error"] for r in rows if "error" in r})[:10], "answered": float(answered.mean()),
            "bundles_used": {b: sum(1 for k in ok if rows[k]["bundle"] == b) for b in {rows[k]["bundle"] for k in ok}},
            "macro_auc": float(np.mean([v["auc"] for v in per.values()])), "statements": per}


def cinc2011(set_a: str | Path, bundle_dirs: list) -> dict:
    from sklearn.metrics import roc_auc_score

    from .diagnose import window_quality
    from .io.readers import read_ecg

    set_a = Path(set_a)
    label = {r: 1 for r in (set_a / "RECORDS-unacceptable").read_text().split()}
    label.update({r: 0 for r in (set_a / "RECORDS-acceptable").read_text().split()})
    reg = _registry(bundle_dirs)
    score = {"good": 0, "usable": 1, "unreadable": 2, "reader rejected": 3}
    rows = []
    for rec, bad in sorted(label.items()):
        h = set_a / f"{rec}.hea"
        try:
            ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
            verdict = window_quality(ecg)["verdict"]
            status = reg(ecg)["status"]
        except Exception as e:
            verdict, status = "reader rejected", f"rejected: {str(e)[:50]}"
        rows.append({"record": rec, "unacceptable": bad, "verdict": verdict, "status": status})
    y = np.array([r["unacceptable"] for r in rows])
    declined = np.array([r["status"] == "refused" or r["status"].startswith("rejected") for r in rows])
    s = np.array([score[r["verdict"]] for r in rows])
    reasons = {}
    for r in rows:
        if r["status"].startswith("rejected"):
            reasons[r["status"]] = reasons.get(r["status"], 0) + 1
    return {"dataset": "PhysioNet/CinC 2011 set A", "n": len(rows), "unacceptable": int(y.sum()),
            "declined_when_unacceptable": float(declined[y == 1].mean()),
            "declined_when_acceptable": float(declined[y == 0].mean()),
            "caution_or_declined_when_acceptable": float(((s >= 1) | declined)[y == 0].mean()),
            "gate_auc": float(roc_auc_score(y, s)), "reader_rejections": reasons,
            "verdicts": {v: {"acceptable": int(((s == k) & (y == 0)).sum()), "unacceptable": int(((s == k) & (y == 1)).sum())}
                         for v, k in score.items()}}


def _isp_reference(target: list) -> dict:
    """Median PR, QRS, QT (ms; 1000 Hz so samples = ms) over complete P-QRS-T beats."""
    seq = sorted(target, key=lambda t: t[1])
    pr, qrs, qt = [], [], []
    for k, (kind, on, off) in enumerate(seq):
        if kind != 1:
            continue
        qrs.append(off - on)
        prev = [b for b in seq[max(0, k - 2):k] if b[0] == 0]
        if prev:
            pr.append(on - prev[-1][1])
        nxt = [b for b in seq[k + 1:k + 3] if b[0] == 2]
        if nxt:
            qt.append(nxt[0][2] - on)
    med = lambda v: float(np.median(v)) if v else np.nan
    return {"pr_ms": med(pr), "qrs_ms": med(qrs), "qt_ms": med(qt)}


def isp(root: str | Path, n_boot: int = 2000) -> dict:
    import pandas as pd

    from .delineation.measure_learned import measure_learned
    from .io.ecg import resample
    from .io.readers import read_ecg
    from .measure import measure

    root = Path(root)
    tol = {"pr_ms": 20, "qrs_ms": 10, "qt_ms": 20}
    rows = []
    for split in ("train", "test"):
        meta = pd.read_csv(root / f"{split}_isp_delineation_data.csv")
        for _, m in meta.iterrows():
            h = root / f"{split}_data" / f"{m['file_name']}.hea"
            ref = _isp_reference(ast.literal_eval(m["target"]))
            try:
                ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
                x = resample(ecg, 500.0)
                c, l = measure(x, 500), measure_learned(x, 500, mode="learned")
            except Exception:
                c, l = {}, {}
            rows.append({"ref": ref, "classical": c, "learned": l})
    out = {"dataset": "ISP delineation (Zenodo 14679837)", "n": len(rows), "intervals": {}}
    rng = np.random.default_rng(0)
    for k in ("pr_ms", "qrs_ms", "qt_ms"):
        ref = np.array([r["ref"][k] for r in rows], float)
        est = {m: np.array([(r[m].get(k) if r[m].get("ok") and r[m].get(k) is not None else np.nan) for r in rows], float)
               for m in ("classical", "learned")}
        common = np.isfinite(ref) & np.isfinite(est["classical"]) & np.isfinite(est["learned"])
        e = {m: np.abs(est[m] - ref) for m in est}
        row = {"n_reference": int(np.isfinite(ref).sum()), "n_common": int(common.sum()), "tolerance_ms": tol[k]}
        for m in est:
            ok = np.isfinite(ref) & np.isfinite(est[m])
            row[m] = {"median_abs_error_common": float(np.median(e[m][common])),
                      "within_tolerance_common": float((e[m][common] <= tol[k]).mean()),
                      "within_tolerance_all": float((e[m][np.isfinite(ref)] <= tol[k]).sum() / max(1, np.isfinite(ref).sum())),
                      "bias_ms": float(np.median((est[m] - ref)[ok]))}
        idx = rng.integers(0, common.sum(), (n_boot, common.sum()))
        d = np.median(e["learned"][common][idx], 1) - np.median(e["classical"][common][idx], 1)
        row["learned_minus_classical_median_error_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out["intervals"][k] = row
    return out


def run(code_root, cinc_root, isp_root, bundle_dirs, out) -> dict:
    from . import results

    report = {"code_test": code_test(code_root, bundle_dirs), "cinc2011": cinc2011(cinc_root, bundle_dirs),
              "isp": isp(isp_root)}
    results.write(Path(out), "extra_evals", report)
    print(json.dumps({"code_test_macro_auc": report["code_test"]["macro_auc"],
                      "cinc2011": {k: report["cinc2011"][k] for k in ("declined_when_unacceptable", "declined_when_acceptable", "gate_auc")},
                      "isp": {k: {m: report["isp"]["intervals"][k][m]["median_abs_error_common"] for m in ("classical", "learned")}
                              for k in report["isp"]["intervals"]}}, indent=1), flush=True)
    return report
