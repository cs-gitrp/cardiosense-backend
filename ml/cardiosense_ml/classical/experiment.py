"""The pre-registered run, start to finish (rules: kaggle/job_classical_reader.py): choose inside the training folds,
calibrate and decide on the calibration fold, write the choices down, then read the test fold once."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import conformal, results
from ..evidence import stats
from ..metrics import ece
from . import council, trees
from . import train as T
from .features import NAMES


def _votes(calls: np.ndarray) -> np.ndarray:
    """likely 1 / unlikely 0 / can't tell -1 are already YES / NO / NONE; no call (-2) is no vote."""
    return np.where(calls < -1, council.NONE, calls).astype(np.int8)


def rule_matrix(verdicts: np.ndarray, rule_codes: list[str], codes: list[str], counts: dict) -> np.ndarray:
    out = np.full((len(verdicts), len(codes)), council.NONE, np.int8)
    for j, c in enumerate(codes):
        if c in counts:
            out[:, j] = council.rule_vote(verdicts[:, rule_codes.index(c)], counts[c])
    return out


def run(data: dict, out: str | Path, *, train_folds=range(1, 9), cal_fold: int = 9, test_fold: int = 10, threads: int = 4,
        max_trees: int = T.MAX_TREES, n_boot: int = 2000, configs=tuple(T.CONFIGS)) -> dict:
    """data: ecg_id, fold, patient [n]; x [n, features], ok [n]; y [n, findings], codes, names {code: words};
    rules, rules_unknown [n, rules] verdicts, rule_codes; deep: {"p", "calls"} [n, findings] (NaN / -2 where absent) or
    None; refs: {name: [n, k]} offline reference features."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
    fold, y, x, ok, codes = data["fold"], data["y"], data["x"], data["ok"], list(data["codes"])
    in_train = np.isin(fold, list(train_folds)) & ok
    cal, test = (fold == cal_fold), (fold == test_fold)
    keep = [j for j in range(len(codes)) if y[np.isin(fold, list(train_folds)), j].sum() >= T.MIN_TRAIN_POS]
    codes, y = [codes[j] for j in keep], y[:, keep]
    deep = {k: v[:, keep] for k, v in data["deep"].items()} if data.get("deep") else None
    say(f"{len(codes)} findings, {in_train.sum()} training / {(cal & ok).sum()} calibration records read")

    # ---- inside the training folds
    group = (fold[in_train].astype(int) - 1) // 2
    cv = {}
    for name in configs:
        cv[name] = T.cross_validate(x[in_train], y[in_train], group, name, threads, max_trees)
        say(f"tree size {name}: mean cross-validated AUC {cv[name]['mean_auc']:.4f}")
    config = max(cv, key=lambda k: cv[k]["mean_auc"])
    models = T.fit_all(x[in_train], y[in_train], config, cv[config]["n_trees"], threads)
    say(f"chosen {config}; trees per finding {min(cv[config]['n_trees'])}-{max(cv[config]['n_trees'])}")
    refs, ref_cv = {}, {}
    for name, xr in (data.get("refs") or {}).items():
        ref_cv[name] = T.cross_validate(xr[in_train], y[in_train], group, config, threads, max_trees)
        refs[name] = T.fit_all(xr[in_train], y[in_train], config, ref_cv[name]["n_trees"], threads)
        say(f"reference {name} ({xr.shape[1]} features): mean cross-validated AUC {ref_cv[name]['mean_auc']:.4f}")

    # ---- the calibration fold: probabilities, calls, what is shown, which rules vote
    c9 = cal & ok
    raw9 = T.raw_outputs(models, x[c9])
    ab = np.array([T.platt(raw9[:, j], y[c9, j]) for j in range(len(codes))])
    p9 = T.probabilities(raw9, ab)
    fit = conformal.fit(p9, y[c9], *T.ALPHA)
    chosen = T.choose_on_cal(codes, y[c9], p9)
    rule_codes = list(data["rule_codes"])
    counts = {c: council.rule_counts(data["rules"][cal, rule_codes.index(c)], y[cal, codes.index(c)])
              for c in rule_codes if c in codes}
    auc9 = stats.auc_columns(y[c9], p9)
    choices = {"config": config, "cv": cv, "reference_cv": {k: {"mean_auc": v["mean_auc"]} for k, v in ref_cv.items()},
               "codes": codes, "platt": ab.tolist(), "conformal": conformal.to_json(fit), "not_shown": chosen,
               "calibration_auc": [stats.r4(a) for a in auc9], "rules": counts}
    (out / "choices.json").write_text(json.dumps(choices, indent=1))
    say(f"choices written: {sum(v is None for v in chosen.values())} findings go to the test fold")

    # ---- the test fold, once
    c10 = test & ok
    raw10 = T.raw_outputs(models, x[c10])
    p10, y10 = T.probabilities(raw10, ab), y[c10]
    calls10 = conformal.predict(p10, fit)
    status = T.confirm_on_test(codes, chosen, y10, p10, calls10)
    shipped = np.array([status[c] is None for c in codes])
    W = council.patient_weights(data["patient"][c10], n_boot)
    ps = {"classical": p10, **{f"ref_{k}": T.raw_outputs(m, data["refs"][k][c10]) for k, m in refs.items()}}
    if deep:
        ps["deep"] = deep["p"][c10]
    auc = {k: stats.auc_columns(y10, p) for k, p in ps.items()}
    boots = T.auc_boots(y10, ps, W)
    everything = np.ones(len(codes), bool)
    macro = {k: {"all": T.macro_table(auc[k], boots[k], everything), "shipped": T.macro_table(auc[k], boots[k], shipped)}
             for k in ps}
    paired = {}
    for k in ps:
        if k != "classical":
            with stats._quiet():
                paired[k] = {g: {"classical_minus_this": stats.r4(np.nanmean(auc["classical"][m]) - np.nanmean(auc[k][m])),
                                 "ci95": council._ci(np.nanmean(boots["classical"][:, m], 1) - np.nanmean(boots[k][:, m], 1))}
                             for g, m in (("all", everything), ("shipped", shipped))}
    rep = conformal.report(p10, y10, fit)
    rows = []
    for j, c in enumerate(codes):
        yj = y10[:, j].astype(bool)
        row = {"code": c, "name": data["names"].get(c, c), "shown": bool(shipped[j]), "not_shown_because": status[c],
               "training_positives": int(y[in_train, j].sum()), "calibration_positives": int(y[c9, j].sum()),
               "test_positives": int(yj.sum()), "trees": cv[config]["n_trees"][j], "calibration_auc": stats.r4(auc9[j]),
               "auc": {k.removeprefix("ref_"): {"auc": stats.r4(auc[k][j]), "ci95": council._ci(boots[k][:, j])} for k in ps},
               "ece": stats.r4(ece(y10[:, j], p10[:, j])), "brier": stats.r4(((p10[:, j] - yj) ** 2).mean()),
               "missed": stats.r4((calls10[yj, j] == 0).mean()) if yj.any() else None,
               "wrong_likely": stats.r4((calls10[~yj, j] == 1).mean()), "cant_tell": stats.r4((calls10[:, j] == -1).mean()),
               "likely_calls": rep[j]["present_calls"], "unlikely_calls": rep[j]["absent_calls"]}
        if deep:
            row["classical_minus_deep"] = {"value": stats.r4(auc["classical"][j] - auc["deep"][j]),
                                           "ci95": council._ci(boots["classical"][:, j] - boots["deep"][:, j])}
        rows.append(row)
    reader_ok = macro["classical"]["shipped"]["macro_auc"] >= T.TEST_MACRO if shipped.any() else False
    sh = {k: ([v[j] for j in np.flatnonzero(shipped)] if len(v) == len(codes) else v) for k, v in fit.items()}
    say(f"test fold read: macro AUC {macro['classical']['all']['macro_auc']} over all, "
        f"{macro['classical']['shipped']['macro_auc']} over the {shipped.sum()} shown")

    # ---- the export and its parity on every test record
    a = trees.flatten([m.dump_model() for m in models])
    from ..ort_session import ort_session

    sess = ort_session(trees.to_onnx(a, x.shape[1], len(codes), ab).SerializeToString())
    onnx_raw, onnx_p = sess.run(None, {"x": x[c10]})
    ex = trees.Explainer(a, x.shape[1], len(codes))
    look = np.flatnonzero(c10)[:200]
    mine = np.stack([ex(x[i]) for i in look])
    theirs = np.stack([m.predict(x[look], pred_contrib=True) for m in models], axis=1)
    parity = {"records": int(c10.sum()), "raw_max_abs_diff": float(np.abs(onnx_raw - raw10).max()),
              "probability_max_abs_diff": float(np.abs(onnx_p - p10).max()), "contribution_records": len(look),
              "contribution_max_abs_diff": float(np.abs(mine - theirs[:, :, :-1]).max()),
              "sum_max_abs_diff": float(np.abs(mine.sum(2) + ex.bias - raw10[:len(look)]).max()), "tolerance": T.PARITY}
    if max(parity["raw_max_abs_diff"], parity["contribution_max_abs_diff"], parity["sum_max_abs_diff"]) > T.PARITY:
        raise RuntimeError(f"export does not match LightGBM: {parity}")
    say("parity", parity)

    reader = {"dataset": "PTB-XL 1.0.3", "folds": {"train": list(map(int, train_folds)), "calibration": cal_fold, "test": test_fold},
              "records_read": {"train": int(in_train.sum()), "calibration": int(c9.sum()), "test": int(c10.sum())},
              "records_not_read": {"test": int((test & ~ok).sum())}, "tree_size": config, "alpha": list(T.ALPHA),
              "resamples": n_boot, "macro": macro, "paired": paired, "shown": int(shipped.sum()), "reader_ships": bool(reader_ok),
              "calls_per_ecg": conformal.record_report(p10[:, shipped], y10[:, shipped], sh),
              "mean_ece": stats.r4(np.mean([r["ece"] for r in rows if r["shown"]])), "parity": parity, "statements": rows}
    results.write(out, "classical_reader", reader)

    # ---- the council, on every test record the deep model read
    meaning = None
    if deep is not None and shipped.any():
        s = np.flatnonzero(shipped)
        mine10 = np.full((test.sum(), len(codes)), council.NONE, np.int8)
        mine10[ok[test]] = _votes(calls10)
        args = dict(codes=[codes[j] for j in s], model=_votes(deep["calls"][test])[:, s], classical=mine10[:, s], y=y[test][:, s],
                    p=deep["p"][test][:, s], patients=data["patient"][test], n_boot=n_boot)
        meaning = council.analyse(rules=rule_matrix(data["rules"][test], rule_codes, codes, counts)[:, s], **args)
        other = council.analyse(rules=rule_matrix(data["rules_unknown"][test], rule_codes, codes, counts)[:, s], **args)
        meaning["sex_and_age_unknown"] = {k: other[k] for k in ("model_likely", "model_unlikely", "rates")}
        meaning["rules"] = counts
        results.write(out, "council", meaning)
        # every vote, for descriptions added later (worded.py); nothing here decides anything
        np.savez_compressed(out / "test_votes.npz", ecg_id=data["ecg_id"][test], patient=data["patient"][test], codes=np.array(codes),
                            shown=shipped, y=y[test], model=_votes(deep["calls"][test]), model_p=deep["p"][test], classical=mine10,
                            rules=rule_matrix(data["rules"][test], rule_codes, codes, counts))
        say("council:", json.dumps({k: meaning["model_likely"][k] for k in ("agree", "disagree", "cant_tell", "all")}))

    if shipped.any():
        s = np.flatnonzero(shipped)
        norm = in_train & (y[:, codes.index("NORM")] == 1) if "NORM" in codes else in_train
        with stats._quiet():
            lo, hi = np.nanpercentile(x[norm], 5, axis=0), np.nanpercentile(x[norm], 95, axis=0)
        typical = {n: [round(float(u), 4), round(float(v), 4)] for n, u, v in zip(NAMES, lo, hi) if np.isfinite(u)}
        required = [n for n, miss in zip(NAMES, np.isnan(x[in_train]).any(0)) if not miss]
        pick = np.flatnonzero(c9)[:12]
        kept = [models[j] for j in s]
        T.export_bundle(out / "bundle", [codes[j] for j in s], data["names"], [m.dump_model() for m in kept], ab[s], sh,
                        {"ships": bool(reader_ok), "not_shown": {c: r for c, r in status.items() if r}, "rules": counts,
                         "test": {k: reader[k] for k in ("dataset", "folds", "records_read", "macro", "paired", "calls_per_ecg",
                                                         "mean_ece", "parity")},
                         "statements": [rows[j] for j in s], "council": meaning}, NAMES, required, typical, x[pick], kept)
    say("done")
    return {"reader": reader, "council": meaning}
