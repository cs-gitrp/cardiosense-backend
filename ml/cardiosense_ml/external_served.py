"""External validation of the served product: hospitals in other countries, read exactly as uploads are.

Each record (CinC 2020/2021 format: Georgia US, CPSC 2018 China, Chapman-Shaoxing and Ningbo China) is read by the
input layer at its own sampling rate, routed by the Registry to the bundle that can read it (combined, light or
partial), and given the full reading (quality gate, calls). No retraining, no tuning on these data.

Per dataset and mapped statement (PTBXL_TO_SNOMED, at least `min_pos` cases): AUC with a bootstrap CI over the
records the product answered, and over all records (probabilities from the routed bundle even where the gate
declined, so declining cannot flatter the numbers); how often and why it declined; and, for the calls, wrong "likely"
and missed findings per record over the mapped statements only.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_W: dict = {}


def _init(bundle_dirs: list[str]):
    from .diagnose import Registry

    _W["reg"] = Registry(bundle_dirs)


def _one(args):
    hea, codes = args
    from .data.challenge import PTBXL_TO_SNOMED, parse_comments
    from .io.readers import read_ecg

    hea = Path(hea)
    try:
        files = {hea.name: hea.read_bytes()}
        for ext in (".mat", ".dat"):
            f = hea.with_suffix(ext)
            if f.exists():
                files[f.name] = f.read_bytes()
        ecg = read_ecg(files)
    except Exception as e:
        return {"record": hea.stem, "error": f"read: {type(e).__name__}"}
    dx = parse_comments(hea)["dx"]
    y = [int(any(c in dx for c in PTBXL_TO_SNOMED[lab])) for lab in codes]
    reg = _W["reg"]
    m = reg.pick(ecg)
    try:
        p, _ = m.probabilities(ecg)
    except Exception as e:
        return {"record": hea.stem, "error": f"model: {type(e).__name__}", "y": y}
    r = m(ecg)
    calls = {s["code"]: s["call"] for s in r.get("statements", [])}
    return {"record": hea.stem, "y": y, "p": p.astype(np.float32), "bundle": m.bundle["name"], "status": r["status"],
            "reason": r.get("reason"), "calls": [calls.get(c) for c in codes],
            "seconds": round(ecg.seconds, 1), "fs": ecg.fs}


def _summarise(name, heas, res, codes, col, min_pos, n_boot, out, report, t0):
    """Scores for one dataset into report["datasets"][name] (records read through the product)."""
    from . import metrics, plots

    ok = [r for r in res if "p" in r]
    errors = {}
    for r in res:
        if "error" in r:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    if not ok:
        report["datasets"][name] = {"n_files": len(heas), "errors": errors}
        return
    y = np.array([r["y"] for r in ok])
    p = np.stack([r["p"] for r in ok])[:, col]
    answered = np.array([r["status"] != "refused" for r in ok])
    per, rows = {}, []
    for k, lab in enumerate(codes):
        pos = int(y[:, k].sum())
        if pos < min_pos or pos == len(y):
            continue
        auc_all = metrics.binary_report(y[:, k], p[:, k])["auc"]
        ya, pa = y[answered, k], p[answered, k]
        auc_ans = metrics.binary_report(ya, pa)["auc"] if 0 < ya.sum() < len(ya) else None
        ci = metrics.bootstrap_ci(lambda a, b: metrics.binary_report(a, b)["auc"], ya, pa, n=n_boot) \
            if auc_ans is not None else None
        per[lab] = {"n_pos": pos, "auc_answered": auc_ans, "ci95": ci, "auc_all_records": auc_all}
        if auc_ans is not None:
            rows.append((f"{lab} (n={pos})", auc_ans, ci["low"], ci["high"]))
    calls = np.array([r["calls"] for r in ok], dtype=object)[answered]
    ya = y[answered].astype(bool)
    wrong = float(np.mean([sum(1 for c, t in zip(cs, ts) if c == "likely" and not t) for cs, ts in zip(calls, ya)])) if len(ya) else None
    missed = float(np.mean([sum(1 for c, t in zip(cs, ts) if c == "unlikely" and t) for cs, ts in zip(calls, ya)])) if len(ya) else None
    reasons = {}
    for r in ok:
        if r["status"] == "refused":
            key = (r["reason"] or "")[:70]
            reasons[key] = reasons.get(key, 0) + 1
    aucs = [v["auc_answered"] for v in per.values() if v["auc_answered"] is not None]
    report["datasets"][name] = {
        "n_files": len(heas), "n_read": len(ok), "read_errors": errors,
        "answered": float(answered.mean()), "declined_reasons": reasons,
        "bundles_used": {b: sum(1 for r in ok if r["bundle"] == b) for b in {r["bundle"] for r in ok}},
        "macro_auc_answered": float(np.mean(aucs)) if aucs else None,
        "macro_auc_all_records": float(np.mean([v["auc_all_records"] for v in per.values()])) if per else None,
        "wrong_likely_per_record_mapped": wrong, "missed_per_record_mapped": missed,
        "median_seconds": float(np.median([r["seconds"] for r in ok])),
        "statements": per}
    if rows:
        plots.forest(rows, out / "figures" / "external", f"served_{name}", xlabel="AUC (no retraining)")
    d = report["datasets"][name]
    print(f"{name}: read {len(ok)}/{len(heas)}, answered {d['answered']:.1%}, macro AUC answered "
          f"{d['macro_auc_answered']} all {d['macro_auc_all_records']} ({(time.time() - t0) / 60:.0f} min)",
          flush=True)


def run(bundle_dirs: list[str | Path], datasets: dict[str, Path], out: str | Path, per_dataset: int = 3000,
        min_pos: int = 25, n_boot: int = 500, workers: int = 4, seed: int = 0) -> dict:
    from . import metrics, plots, results
    from .data.challenge import PTBXL_TO_SNOMED
    from .diagnose import Diagnoser

    out = Path(out)
    t0 = time.time()
    classes = [s["code"] for s in Diagnoser(bundle_dirs[0]).bundle["statements"]]
    codes = [lab for lab in PTBXL_TO_SNOMED if lab in classes]
    col = [classes.index(c) for c in codes]
    report = {"bundles": [Path(b).name for b in bundle_dirs], "statements": codes, "per_dataset_sample": per_dataset,
              "datasets": {}}
    rng = np.random.default_rng(seed)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=([str(b) for b in bundle_dirs],)) as pool:
        for name, root in datasets.items():
            heas = sorted(Path(root).rglob("*.hea"))
            if per_dataset and len(heas) > per_dataset:
                heas = [heas[i] for i in sorted(rng.choice(len(heas), per_dataset, replace=False))]
            res = list(pool.map(_one, [(str(h), codes) for h in heas], chunksize=8))
            _summarise(name, heas, res, codes, col, min_pos, n_boot, out, report, t0)
    results.write(out, "external_served", report)
    return report


# SPH (Shandong Provincial Hospital, Figshare collection 5779802, CC0): AHA statement codes -> PTB-XL statements, only
# where the meaning is the same; modifiers ("161+332": inferior MI, old) keep their base code. Ambiguous ones (ST
# deviation, T-wave abnormality, axis deviation, early repolarisation) are left out rather than guessed.
AHA_TO_PTBXL = {"1": "NORM", "21": "STACH", "22": "SBRAD", "23": "SARRH", "30": "PAC", "50": "AFIB", "51": "AFLT",
                "60": "PVC", "82": "1AVB", "88": "3AVB", "101": "LAFB", "102": "LPFB", "104": "CLBBB", "105": "IRBBB",
                "106": "CRBBB", "108": "WPW", "125": "LVOLT", "140": "LAO/LAE", "142": "LVH", "143": "RVH",
                "148": "LNGQT", "160": "AMI", "161": "IMI", "165": "ASMI"}


def _sph_labels(aha: str, codes: list[str]) -> list[int]:
    base = {t.split("+")[0] for t in str(aha).split(";")}
    mapped = {AHA_TO_PTBXL[b] for b in base if b in AHA_TO_PTBXL}
    return [int(c in mapped) for c in codes]


def _one_sph(args):
    path, y, codes = args
    import h5py

    from .io.ecg import LEADS, build

    try:
        x = np.asarray(h5py.File(path, "r")["ecg"][:], np.float64)  # [12, n] mV at 500 Hz, standard order
        ecg = build({lead: x[j] for j, lead in enumerate(LEADS)}, 500.0, "sph", units="mV")
    except Exception as e:
        return {"record": Path(path).stem, "error": f"read: {type(e).__name__}"}
    reg = _W["reg"]
    m = reg.pick(ecg)
    try:
        p, _ = m.probabilities(ecg)
    except Exception as e:
        return {"record": Path(path).stem, "error": f"model: {type(e).__name__}", "y": y}
    r = m(ecg)
    calls = {s["code"]: s["call"] for s in r.get("statements", [])}
    return {"record": Path(path).stem, "y": y, "p": p.astype(np.float32), "bundle": m.bundle["name"],
            "status": r["status"], "reason": r.get("reason"), "calls": [calls.get(c) for c in codes],
            "seconds": round(ecg.seconds, 1), "fs": ecg.fs}


def run_sph(bundle_dirs: list, records_dir: str | Path, metadata_csv: str | Path, out: str | Path,
            min_pos: int = 25, n_boot: int = 500, workers: int = 4) -> dict:
    """SPH records present in records_dir (a sample of <id>.h5 files) through the product, scored like run()."""
    import pandas as pd

    from . import results
    from .diagnose import Diagnoser

    out, t0 = Path(out), time.time()
    classes = [s["code"] for s in Diagnoser(bundle_dirs[0]).bundle["statements"]]
    codes = sorted({c for c in AHA_TO_PTBXL.values() if c in classes})
    col = [classes.index(c) for c in codes]
    meta = pd.read_csv(metadata_csv).set_index("ECG_ID")
    files = sorted(Path(records_dir).glob("*.h5"))
    args = [(str(f), _sph_labels(meta.at[f.stem, "AHA_Code"], codes), codes) for f in files if f.stem in meta.index]
    report = {"bundles": [Path(b).name for b in bundle_dirs], "statements": codes, "label_map": AHA_TO_PTBXL,
              "datasets": {}}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=([str(b) for b in bundle_dirs],)) as pool:
        res = list(pool.map(_one_sph, args, chunksize=8))
    _summarise("sph_shandong_china", files, res, codes, col, min_pos, n_boot, out, report, t0)
    results.write(out, "external_served_sph", report)
    return report


# Chongqing ACS (Figshare 29925314, CC0): every patient had coronary angiography. PTB-XL has no STEMI statement and
# its infarct statements are mostly old infarcts, so this asks only whether grouped scores, fixed beforehand, rank
# the angiographic labels.
CQ_GROUPS = {"any_infarct": ["ALMI", "AMI", "ASMI", "ILMI", "IMI", "IPLMI", "IPMI", "LMI", "PMI"],
             "injury": ["INJAL", "INJAS", "INJIL", "INJIN", "INJLA"],
             "ischaemia_st": ["ISCAL", "ISCAN", "ISCAS", "ISCIL", "ISCIN", "ISCLA", "ISC_", "STD_", "NST_", "STE_"]}
CQ_TARGETS = ["AMI", "STEMI", "NSTEMI", "OMI", "UA"]


def _one_plain(path):
    from .io.readers import read_ecg

    h = Path(path)
    try:
        ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
        m = _W["reg"].pick(ecg)
        p, _ = m.probabilities(ecg)
        return {"record": h.stem, "p": p.astype(np.float32), "status": m(ecg)["status"]}
    except Exception as e:
        return {"record": h.stem, "error": f"{type(e).__name__}"}


def run_chongqing(bundle_dirs: list, records_dir, labels_csv, out, n: int = 3000, workers: int = 3, n_boot: int = 500,
                  seed: int = 0) -> dict:
    import pandas as pd

    from . import metrics, results
    from .diagnose import Diagnoser

    classes = [s["code"] for s in Diagnoser(bundle_dirs[0]).bundle["statements"]]
    lab = pd.read_csv(labels_csv)
    lab = lab.sample(min(n, len(lab)), random_state=seed)
    paths = [str(Path(records_dir) / f"{Path(r).stem}.hea") for r in lab["ecg_row_record"]]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=([str(b) for b in bundle_dirs],)) as pool:
        res = list(pool.map(_one_plain, paths, chunksize=8))
    ok = [k for k, r in enumerate(res) if "p" in r]
    p = np.stack([res[k]["p"] for k in ok])
    scores = {g: p[:, [classes.index(c) for c in cs if c in classes]].max(1) for g, cs in CQ_GROUPS.items()}
    scores["combined"] = np.max(np.stack(list(scores.values())), 0)
    table = {}
    for t in CQ_TARGETS:
        y = lab[t].to_numpy()[ok].astype(int)
        if 0 < y.sum() < len(y):
            table[t] = {"positives": int(y.sum()), **{g: {"auc": float(metrics.binary_report(y, s)["auc"]),
                        "ci95": metrics.bootstrap_ci(lambda a, b: metrics.binary_report(a, b)["auc"], y, s, n=n_boot)}
                        for g, s in scores.items()}}
    report = {"dataset": "Chongqing ACS (Figshare 29925314), labelled split, fixed random sample",
              "n_sample": len(paths), "n_read": len(ok), "answered": float(np.mean([res[k]["status"] != "refused" for k in ok])),
              "groups": CQ_GROUPS, "targets": table}
    results.write(Path(out), "external_chongqing", report)
    return report
