"""Model bundles and the diagnosis step the API serves.

A bundle is a folder with `model.onnx` (the whole prediction path, see export.py) and `bundle.json`: the classes with
plain names, the calibration baked into the graph, a cut-off per statement chosen on the validation fold, and the
test-fold numbers for every statement, so the product can say how far each statement can be trusted.

Cut-offs: per statement, the one that maximises F1 on the validation fold (PTB-XL fold 9). A statement with fewer
than MIN_VAL_POSITIVES positive validation records gets no cut-off: its probability is still shown, but it is never
"flagged", because a cut-off picked from a handful of cases would be noise.

The test fold (10) is touched only to report numbers, never to choose anything.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .io.ecg import ECG, LEADS, ECGInputError, model_window

BUNDLE_FILE, MODEL_FILE = "bundle.json", "model.onnx"
MIN_VAL_POSITIVES = 10
INTENDED_USE = ("Research demonstration. Not a medical device and not for diagnosis or treatment decisions; "
                "every result must be read by a qualified clinician.")

# PTB-XL diagnostic superclasses (Wagner et al., Sci Data 2020)
SUPERCLASS_NAMES = {
    "NORM": "No diagnostic abnormality (rhythm not assessed)",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def f1_threshold(y: np.ndarray, p: np.ndarray) -> float | None:
    """The probability cut-off maximising F1 (ties -> the higher cut-off), or None with too few positives."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, float)
    pos = int(y.sum())
    if pos < MIN_VAL_POSITIVES or pos == len(y):
        return None
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    last = np.r_[ps[1:] != ps[:-1], True]  # only cut between distinct scores
    f1 = np.where(last, 2 * tp / (tp + fp + pos), -1.0)
    best = f1.max()
    i = int(np.flatnonzero(f1 == best)[0])  # first (highest-threshold) index with the best F1
    return float(ps[i])


def _at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    y = np.asarray(y).astype(bool)
    flag = p >= t
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    fn, tn = int((~flag & y).sum()), int((~flag & ~y).sum())
    return {"sensitivity": tp / (tp + fn) if tp + fn else None, "specificity": tn / (tn + fp) if tn + fp else None,
            "ppv": tp / (tp + fp) if tp + fp else None}


def _scenarios(preds) -> list[str]:
    """Scenarios every member predicted on both validation and test (lead-presence-aware runs, masks.EVAL_SCENARIOS)."""
    keys = set.intersection(*[set(z.files) for z in preds])
    return sorted(k[len("test_logits_"):] for k in keys
                  if k.startswith("test_logits_") and f"val_logits_{k[len('test_logits_'):]}" in keys)


def _statement_numbers(classes, names, val_y, val_p, test_y, test_p, n_boot) -> list[dict]:
    """Per statement: the cut-off chosen on validation, and test AUC (95% CI), sensitivity, specificity, PPV."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    statements = []
    for j, c in enumerate(classes):
        t = f1_threshold(val_y[:, j], val_p[:, j])
        yt, pt = test_y[:, j], test_p[:, j]
        auc = ci = None
        if 0 < yt.sum() < len(yt):
            auc = float(roc_auc_score(yt, pt))
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(yt), len(yt))
                if 0 < yt[i].sum() < len(i):
                    boots.append(roc_auc_score(yt[i], pt[i]))
            ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None
        statements.append({
            "code": c, "name": (names or {}).get(c, c), "threshold": t,
            "test": {"auc": auc, "auc_ci95": ci, "positives": int(yt.sum()), "n": int(len(yt)),
                     **(_at(yt, pt, t) if t is not None else {})},
            "val_positives": int(val_y[:, j].sum()),
        })
    return statements


def _alpha_key(a) -> str:
    """Fit key: "0.1" (one alpha both ways) or "0.1/0.005" (miss rate / wrong-"likely" rate)."""
    return f"{a[0]:g}/{a[1]:g}" if isinstance(a, (tuple, list)) else str(a)


def _conformal_block(val_p, val_y, test_p, test_y, alphas) -> dict:
    from . import conformal

    fits = {_alpha_key(a): (conformal.fit(val_p, val_y, a[0], a[1]) if isinstance(a, (tuple, list))
                            else conformal.fit(val_p, val_y, a)) for a in alphas}
    return {"fits": {k: conformal.to_json(f) for k, f in fits.items()},
            "test": {k: conformal.report(test_p, test_y, f) for k, f in fits.items()},
            "test_per_record": {k: conformal.record_report(test_p, test_y, f) for k, f in fits.items()}}


def analysed_part(ecg: ECG, max_seconds: float) -> ECG:
    """The part of a recording a model reads: its first max_seconds."""
    from dataclasses import replace

    n = int(round(max_seconds * ecg.fs))
    return replace(ecg, signal=ecg.signal[:n]) if len(ecg.signal) > n else ecg


def incomplete_leads(ecg: ECG) -> list[str]:
    """Leads that are not fully recorded (absent or only partly recorded)."""
    return [l for j, l in enumerate(LEADS) if not np.isfinite(ecg.signal[:, j]).all()]


def lead_scenario(ecg: ECG) -> str:
    """Which evaluated situation the recorded leads match (as masks.scenario_mask hides them), or "other".

    Give it the analysed part. print3x4: lead II throughout, every other lead recorded only within its own quarter
    of the strip (I, II, III first; aVR, aVL, aVF second; V1-V3 third; V4-V6 last), about a quarter long.
    """
    n = len(ecg.signal)
    fin = np.isfinite(ecg.signal)
    cover = fin.mean(axis=0)
    present = {l for j, l in enumerate(LEADS) if cover[j] > 0}
    if (cover > 0.98).all():
        return "full"
    if len(present) == 12 and cover[LEADS.index("II")] > 0.9:
        tol = 0.05 * n
        ok = True
        for j, l in enumerate(LEADS):
            if l == "II":
                continue
            idx = np.flatnonzero(fin[:, j])
            q = j // 3
            ok &= bool(0.15 <= cover[j] <= 0.40 and idx.min() >= q * n / 4 - tol and idx.max() <= (q + 1) * n / 4 + tol)
        if ok:
            return "print3x4"
    full = {l for j, l in enumerate(LEADS) if cover[j] > 0.98}
    if present == full == {"I", "II", "III", "aVR", "aVL", "aVF"}:
        return "limb6"
    if present == full == {"I"}:
        return "lead1"
    return "other"


def make_bundle(run_dirs: list[str | Path], out_dir: str | Path, *, name: str, version: str,
                names: dict[str, str] | None = None, calibration: str = "temperature_per_label",
                parity_x: np.ndarray | None = None, n_boot: int = 500, notes: str = "",
                limitations: list[str] | None = None, conformal_alphas=(0.05, 0.1),
                default_alpha: float | None = 0.1) -> dict:
    """Export an ensemble of trained runs as a served bundle.

    run_dirs: runs of one task (each with model.pt and predictions.npz from train.py).
    names: class code -> plain name. parity_x: [n, T, 12] mV at 100 Hz, records to check ONNX against PyTorch.
    limitations: plain sentences shown with every reading (what the model does not assess).
    conformal_alphas: class-conditional conformal fits stored (fold 9) with their fold-10 report; default_alpha is
    the one served (None: no calls, probabilities only).
    """
    from . import conformal
    if default_alpha is not None and default_alpha not in conformal_alphas:
        raise ValueError("default_alpha must be one of conformal_alphas")
    from sklearn.metrics import roc_auc_score

    from . import metrics
    from .evaluate import calibrators
    from .export import check_parity, export_onnx

    run_dirs = [Path(d) for d in run_dirs]
    preds = [np.load(d / "predictions.npz") for d in run_dirs]
    classes = [str(c) for c in preds[0]["classes"]]
    for z in preds[1:]:
        if [str(c) for c in z["classes"]] != classes:
            raise ValueError("runs disagree on classes")
        for k in ("val_ids", "test_ids"):
            if not np.array_equal(z[k], preds[0][k]):
                raise ValueError(f"runs disagree on {k}")
    val_z = np.mean([z["val_logits"] for z in preds], axis=0)
    test_z = np.mean([z["test_logits"] for z in preds], axis=0)
    val_y, test_y = preds[0]["val_y"].astype(int), preds[0]["test_y"].astype(int)

    cal, params = calibrators(val_z, val_y)
    if calibration not in cal:
        raise ValueError(f"unknown calibration {calibration!r}; choose from {sorted(cal)}")
    temps = {"none": np.ones(len(classes)),
             "temperature": np.full(len(classes), params["temperature"]),
             "temperature_per_label": np.asarray(params["temperature_per_label"])}[calibration]
    val_p, test_p = cal[calibration](val_z), cal[calibration](test_z)

    statements = _statement_numbers(classes, names, val_y, val_p, test_y, test_p, n_boot)
    by_scenario = {}
    for sc in _scenarios(preds):
        vp = cal[calibration](np.mean([z[f"val_logits_{sc}"] for z in preds], axis=0))
        tp = cal[calibration](np.mean([z[f"test_logits_{sc}"] for z in preds], axis=0))
        by_scenario[sc] = {"macro_auc": float(metrics.macro_auc(test_y, tp)),
                           "statements": _statement_numbers(classes, names, val_y, vp, test_y, tp, n_boot),
                           "conformal": _conformal_block(vp, val_y, tp, test_y, conformal_alphas)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / MODEL_FILE
    io_spec = export_onnx(run_dirs, onnx_path, temperatures=temps)
    onnx_path.with_suffix(".json").unlink(missing_ok=True)  # bundle.json replaces export's side file
    parity = check_parity(onnx_path, run_dirs, parity_x, temperatures=temps) if parity_x is not None else None
    if parity is not None and parity["max_abs_diff"] > 1e-4:
        raise RuntimeError(f"ONNX does not match PyTorch: {parity}")

    cfg = [json.loads((d / "summary.json").read_text())["config"] for d in run_dirs]
    bundle = {
        "name": name, "version": version, "task": cfg[0]["task"], "arch": sorted({c["arch"] for c in cfg}),
        "members": [d.name for d in run_dirs], "created": time.strftime("%Y-%m-%d"),
        "input": {"fs": io_spec["fs"], "leads": list(LEADS), "units": "mV", "min_samples": io_spec["window"],
                  "max_seconds": 10.0, "accepts_missing": io_spec["accepts_missing"]},
        "calibration": {"method": calibration, "temperatures": [float(t) for t in temps], "fit_on": "PTB-XL fold 9"},
        "threshold_rule": f"max F1 on PTB-XL fold 9; none if fewer than {MIN_VAL_POSITIVES} positives there",
        "test": {"dataset": "PTB-XL fold 10", "macro_auc": float(metrics.macro_auc(test_y, test_p)),
                 "ece": float(np.mean([metrics.ece(test_y[:, j], test_p[:, j])
                                       for j in range(len(classes)) if test_y[:, j].sum() > 0])),
                 "by_scenario": by_scenario or None},
        "statements": statements, "parity": parity,
        "conformal": {
            "method": "class-conditional split conformal per statement (see conformal.py), fit on PTB-XL fold 9",
            "default_alpha": default_alpha,
            **_conformal_block(val_p, val_y, test_p, test_y, conformal_alphas),
        },
        "limitations": list(limitations or []),
        "model_sha256": _sha256(onnx_path), "model_bytes": onnx_path.stat().st_size,
        "intended_use": INTENDED_USE, "notes": notes,
    }
    (out_dir / BUNDLE_FILE).write_text(json.dumps(bundle, indent=1, allow_nan=False))
    return bundle


def _label_temperatures(val_z: np.ndarray, val_y: np.ndarray) -> np.ndarray:
    from .evaluate import fit_temperature

    return np.array([fit_temperature(val_z[:, j], val_y[:, j]) if 0 < val_y[:, j].sum() < len(val_y) else 1.0
                     for j in range(val_y.shape[1])])


def make_member_bundle(out_dir: str | Path, *, name: str, version: str, classes: list[str], names: dict | None,
                       models: list[dict], val_y: np.ndarray, test_y: np.ndarray, scenarios: dict | None = None,
                       limitations: list[str] | None = None, notes: str = "", n_boot: int = 500,
                       conformal_alphas=((0.1, 0.005), (0.1, 0.01), (0.05, 0.005), 0.1),
                       default_alpha=(0.1, 0.005), route: dict | None = None) -> dict:
    """A bundle of several models whose inputs were built by serving.py exactly as the API builds them.

    models: dicts with onnx (path), prep, fs, max_seconds, accepts_missing, runs (names), and val_z / test_z: the
    model's logits on PTB-XL folds 9 / 10 through the serving path (rows aligned with val_y / test_y).
    scenarios: {name: [{"val_z", "test_z"} per model]} for lead-presence-aware models (same order as models).
    Everything is fitted on fold 9; fold 10 only reports.
    route: makes this a routed bundle (Registry): {"score": "wander_mV", "above": mV, "replaces": bundle name,
    "evidence": {...}}: it reads, instead of the bundle it replaces, the ECGs whose score is above the threshold.
    """
    import shutil

    if route is not None:
        _check_route(route)

    from . import metrics, serving
    from .evaluate import sigmoid

    if default_alpha is not None and _alpha_key(default_alpha) not in {_alpha_key(a) for a in conformal_alphas}:
        raise ValueError("default_alpha must be one of conformal_alphas")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temps = [_label_temperatures(m["val_z"], val_y) for m in models]
    cal = lambda z, t: sigmoid(z / t)
    val_p = np.mean([cal(m["val_z"], t) for m, t in zip(models, temps)], axis=0)
    test_p = np.mean([cal(m["test_z"], t) for m, t in zip(models, temps)], axis=0)
    singles = [cal(m["test_z"], t) for m, t in zip(models, temps)]
    single_auc = [float(metrics.macro_auc(test_y, sp)) for sp in singles]
    combined_auc = float(metrics.macro_auc(test_y, test_p))
    gain = None
    if len(models) > 1:  # paired bootstrap: combination minus the best single model, same resampled records
        best = singles[int(np.argmax(single_auc))]
        rng, diffs = np.random.default_rng(0), []
        for _ in range(200):
            i = rng.integers(0, len(test_y), len(test_y))
            diffs.append(metrics.macro_auc(test_y[i], test_p[i]) - metrics.macro_auc(test_y[i], best[i]))
        gain = {"vs": models[int(np.argmax(single_auc))]["name"], "macro_auc_gain": combined_auc - max(single_auc),
                "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    by_scenario = {}
    for sc, per_model in (scenarios or {}).items():
        vp = np.mean([cal(s_["val_z"], t) for s_, t in zip(per_model, temps)], axis=0)
        tp = np.mean([cal(s_["test_z"], t) for s_, t in zip(per_model, temps)], axis=0)
        by_scenario[sc] = {"macro_auc": float(metrics.macro_auc(test_y, tp)),
                           "statements": _statement_numbers(classes, names, val_y, vp, test_y, tp, n_boot),
                           "conformal": _conformal_block(vp, val_y, tp, test_y, conformal_alphas)}
    entries = []
    for m, t in zip(models, temps):
        dst = out_dir / Path(m["onnx"]).name
        if Path(m["onnx"]).resolve() != dst.resolve():
            shutil.copyfile(m["onnx"], dst)
        entries.append({"name": m["name"], "file": dst.name, "sha256": _sha256(dst), "bytes": dst.stat().st_size,
                        "prep": m["prep"], "fs": m["fs"], "max_seconds": m["max_seconds"],
                        "accepts_missing": m["accepts_missing"], "output": "logits",
                        "temperatures": [float(x) for x in t], "runs": list(m.get("runs", []))})
    bundle = {
        "name": name, "version": version, "task": "all", "arch": [m["name"] for m in models],
        "created": time.strftime("%Y-%m-%d"),
        "input": {"leads": list(LEADS), "units": "mV",
                  "min_seconds": max(serving.needs(m["prep"])["min_seconds"] for m in models),
                  "max_seconds": min(m["max_seconds"] for m in models),
                  "accepts_missing": all(m["accepts_missing"] for m in models)},
        "models": entries,
        "calibration": {"method": "per-statement temperature for each model (fold 9, serving-path inputs); "
                                  "calibrated probabilities averaged across models",
                        "temperatures": [float(x) for x in np.mean(temps, axis=0)], "fit_on": "PTB-XL fold 9"},
        "threshold_rule": f"max F1 on PTB-XL fold 9; none if fewer than {MIN_VAL_POSITIVES} positives there",
        "test": {"dataset": "PTB-XL fold 10, inputs built by serving.py", "macro_auc": combined_auc,
                 "macro_auc_ci95": metrics.bootstrap_ci(metrics.macro_auc, test_y, test_p, n=n_boot),
                 "ece": float(np.mean([metrics.ece(test_y[:, j], test_p[:, j])
                                       for j in range(len(classes)) if test_y[:, j].sum() > 0])),
                 "single_model_macro_auc": dict(zip([m["name"] for m in models], single_auc)),
                 "combination_gain": gain, "by_scenario": by_scenario or None},
        "statements": _statement_numbers(classes, names, val_y, val_p, test_y, test_p, n_boot),
        "conformal": {"method": ("class-conditional split conformal per statement (see conformal.py), fit on PTB-XL "
                                 "fold 9; keys are 'miss rate/wrong-likely rate' (or one rate both ways)"),
                      "default_alpha": None if default_alpha is None else _alpha_key(default_alpha),
                      "promise": ("for each statement, at most 10% of true findings are called 'unlikely' and at most "
                                  "0.5% of absent ones 'likely'; over 71 statements, under 0.36 wrong 'likely' calls "
                                  "per ECG on average") if default_alpha == (0.1, 0.005) else None,
                      **_conformal_block(val_p, val_y, test_p, test_y, conformal_alphas)},
        "limitations": list(limitations or []), "intended_use": INTENDED_USE, "notes": notes,
    }
    if route is not None:
        bundle["route"] = route
    (out_dir / BUNDLE_FILE).write_text(json.dumps(bundle, indent=1, allow_nan=False))
    return bundle


ROUTE_SCORES = ("wander_mV",)


def _check_route(route: dict) -> None:
    if route.get("score") not in ROUTE_SCORES:
        raise ValueError(f"unknown route score {route.get('score')!r}; known: {ROUTE_SCORES}")
    above = route.get("above")
    if not isinstance(above, (int, float)) or not np.isfinite(above) or above < 0:
        raise ValueError(f"route threshold must be a finite number of mV, got {above!r}")
    if not isinstance(route.get("replaces"), str) or not route["replaces"]:
        raise ValueError("route must name the bundle it replaces")


# what each conformal call may honestly claim: wrong for at most alpha of the true class, so "likely", not "present"
CALL_NAMES = {1: "likely", 0: "unlikely", -1: "can't tell"}


def electrode_swaps(ecg: ECG) -> list[dict]:
    """Suspected limb-electrode swaps (reversal.found; PTB-XL fold 10, sinus rhythm: 89% of left/right arm and 84% of
    right arm/left leg swaps caught, 0.5% false alarms). Each carries the electrodes to draw, what the swap does to the
    trace and the evidence, and its own "note" is the sentence the reading shows, so a diagram and the words cannot
    disagree. Only for recordings at 250 Hz or more; never a refusal."""
    from . import reversal
    from .io.ecg import resample

    if ecg.fs < 250:
        return []
    try:
        return reversal.found(resample(ecg, 500.0) if ecg.fs != 500 else ecg.signal, 500)
    except Exception:  # a check must never take the reading down
        return []


def window_quality(ecg: ECG) -> dict:
    """measure.quality() on an ECG at the rate the product judges quality (500 Hz, or as recorded if slower)."""
    from .io.ecg import resample
    from .measure import quality

    fs = 500.0 if ecg.fs >= 250 else ecg.fs
    return quality(resample(ecg, fs) if fs != ecg.fs else ecg.signal, int(round(fs)))


def _input_spec(b: dict) -> dict:
    """What a bundle needs, the same for single-model and member bundles: min/max seconds, partial leads allowed."""
    i = b["input"]
    if "min_seconds" in i:
        return i
    return {**i, "min_seconds": i["min_samples"] / i["fs"]}


class Diagnoser:
    """Loads a bundle once and diagnoses ECGs with it (onnxruntime, CPU). Thread-safe.

    A bundle is either one model (model.onnx, fed by io.ecg.model_window, returning calibrated probabilities) or
    several members (bundle["models"]: each its own ONNX file, serving.py preprocessing, sampling rate and
    per-statement temperatures, returning logits); members' calibrated probabilities are averaged, and the cut-offs,
    conformal fits and test numbers in the bundle describe that average.

    Loading checks every model file against bundle.json and runs one dummy reading per model, so a broken bundle
    fails at start-up, not on a patient's request."""

    def __init__(self, bundle_dir: str | Path):
        import threading

        self.dir = Path(bundle_dir)
        self.bundle = b = json.loads((self.dir / BUNDLE_FILE).read_text())
        if "models" in b:  # a member bundle ("members" in older bundles lists training-run names)
            members = b["models"]
        else:
            for key in ("fs", "min_samples", "max_seconds", "accepts_missing"):
                if key not in b["input"]:
                    raise RuntimeError(f"bundle.json input lacks {key!r}")
            members = [{"file": MODEL_FILE, "sha256": b["model_sha256"], "prep": "window", "fs": b["input"]["fs"],
                        "max_seconds": b["input"]["max_seconds"], "min_samples": b["input"]["min_samples"],
                        "accepts_missing": b["input"]["accepts_missing"], "output": "probabilities"}]
        for m in members:
            f = self.dir / m["file"]
            if _sha256(f) != m["sha256"]:
                raise RuntimeError(f"{f} does not match its bundle.json (wrong or corrupted file, or a git LFS pointer)")
        if len(b["statements"]) != len(b["calibration"]["temperatures"]):
            raise RuntimeError("bundle.json is inconsistent: statements and calibration differ in length")
        self.members = members
        self.spec = _input_spec(b)
        self.alpha = b.get("conformal", {}).get("default_alpha")
        self.route = b.get("route")
        if self.route is not None:
            _check_route(self.route)
        self._sessions: dict = {}
        self._lock = threading.Lock()
        for m in members:
            n = max(int(m.get("min_samples", 0)), int(m["fs"] * m["max_seconds"]))
            probe = self._raw(m, np.zeros((n, 12), np.float32))
            if len(probe) != len(b["statements"]):
                raise RuntimeError(f"{m['file']} gives {len(probe)} outputs for {len(b['statements'])} statements")

    def _session(self, m: dict):
        with self._lock:
            if m["file"] not in self._sessions:
                from .ort_session import ort_session

                self._sessions[m["file"]] = ort_session(self.dir / m["file"], threads=2)
        return self._sessions[m["file"]]

    def _raw(self, m: dict, x: np.ndarray) -> np.ndarray:
        s = self._session(m)
        return s.run(None, {s.get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]

    def _member_input(self, m: dict, ecg: ECG):
        """The member's input for this ECG, built exactly as when the bundle was measured. Raises ECGInputError."""
        if m["prep"] == "window":
            x, notes = model_window(ecg, fs=m["fs"], max_seconds=m["max_seconds"], allow_missing=m["accepts_missing"])
            if len(x) < m["min_samples"]:
                raise ECGInputError(f"The recording is shorter than the {m['min_samples'] / m['fs']:g} s the model needs.")
        else:
            from . import serving

            x, notes = serving.PREPROCESS[m["prep"]](ecg, fs=m["fs"], max_seconds=m["max_seconds"],
                                                     allow_missing=m["accepts_missing"])
            need = serving.needs(m["prep"])["min_seconds"]
            if len(x) < round(need * m["fs"]):
                raise ECGInputError(f"The recording is shorter than the {need:g} s the model needs.")
        finite = np.isfinite(x)
        if not finite.any() or (not m["accepts_missing"] and not finite.all()):
            raise ECGInputError("Part of the analysed signal is not valid numbers.")
        return x, notes

    def probabilities(self, ecg: ECG) -> tuple[np.ndarray, list[str]]:
        """Calibrated probabilities (members averaged) and notes. Raises ECGInputError if a member cannot read it."""
        from .evaluate import sigmoid

        ps, notes = [], []
        for m in self.members:
            x, n = self._member_input(m, ecg)
            out = self._raw(m, x)
            if m.get("output") == "logits":
                out = sigmoid(out / np.asarray(m["temperatures"], float))
            ps.append(out)
            notes += [t for t in n if t not in notes]
        return np.mean(ps, axis=0), notes

    def can_read(self, ecg: ECG) -> str | None:
        """None if this bundle can read the ECG, else why not (the API then tries the next bundle)."""
        part = analysed_part(ecg, self.spec["max_seconds"])
        if incomplete_leads(part) and not self.spec["accepts_missing"]:
            return "needs all 12 leads recorded throughout"
        if ecg.seconds < self.spec["min_seconds"] - 1e-6:
            return f"needs at least {self.spec['min_seconds']:g} s"
        return None

    def info(self) -> dict:
        b = self.bundle
        keys = ("name", "version", "task", "arch", "input", "members", "models", "calibration", "threshold_rule", "test",
                "statements", "conformal", "limitations", "intended_use", "notes", "route")
        return {k: b.get(k) for k in keys}

    def __call__(self, ecg: ECG, routed: dict | None = None) -> dict:
        """Read one ECG. The quality check runs on exactly the part the model reads (the first max_seconds).
        routed: set by Registry when this routed bundle reads the ECG instead of another ({"from", "score", "value"})."""
        b = self.bundle
        model = {"name": b["name"], "version": b["version"]}
        limits = list(b.get("limitations", []))

        def refuse(reason: str, quality: dict | None = None) -> dict:
            return {"status": "refused", "model": model, "reason": reason, "statements": [], "quality": quality,
                    "limitations": limits, "routing": routed}

        part = analysed_part(ecg, self.spec["max_seconds"])
        gone = incomplete_leads(part)
        if gone and not self.spec["accepts_missing"]:
            absent = [l for l in gone if l not in part.present]
            partly = [l for l in gone if l in part.present]
            said = []
            if absent:
                said.append(f"{', '.join(absent)} {'is' if len(absent) == 1 else 'are'} not recorded")
            if partly:
                said.append(f"{', '.join(partly)} {'is' if len(partly) == 1 else 'are'} only partly recorded")
            return refuse(f"This model needs all 12 leads recorded throughout; {' and '.join(said)}.")
        q = window_quality(part)
        quality = {"verdict": q["verdict"], "problems": q["problems"], "seconds": round(part.seconds, 2),
                   "noise_check": q["noise_check"]}
        if q["verdict"] == "unreadable":
            return refuse("The recording quality is too poor for a reliable reading.", quality)
        try:
            p, notes = self.probabilities(ecg)
        except ECGInputError as e:
            return refuse(str(e), quality)
        if len(p) != len(b["statements"]):
            raise RuntimeError(f"the model gives {len(p)} outputs for {len(b['statements'])} statements")
        if not np.isfinite(p).all():
            return refuse("The model could not produce a reading for this recording.", quality)

        scenario = lead_scenario(part)
        if scenario == "full":
            numbers, conf, expected = b["statements"], b.get("conformal"), b["test"]["macro_auc"]
        else:  # cut-offs, calls and per-statement AUCs only where they were fitted for this kind of recording
            sc = (b["test"].get("by_scenario") or {}).get(scenario) or {}
            numbers, conf, expected = sc.get("statements"), sc.get("conformal"), sc.get("macro_auc")
        calls = None
        if self.alpha is not None and conf and str(self.alpha) in conf.get("fits", {}):
            from . import conformal

            calls = conformal.spoken(p, conformal.predict(p[None], conf["fits"][str(self.alpha)])[0])
        out = []
        for j, (s, prob) in enumerate(zip(b["statements"], p)):
            num = numbers[j] if numbers else None
            t = num["threshold"] if num else None
            out.append({"code": s["code"], "name": s["name"], "probability": float(prob),
                        "call": CALL_NAMES[int(calls[j])] if calls is not None else None,
                        "threshold": t, "flagged": bool(t is not None and prob >= t),
                        "test_auc": num["test"]["auc"] if num else None})
        out.sort(key=lambda r: -r["probability"])

        cautions = list(ecg.cautions)
        if q["verdict"] == "usable":
            cautions.append("Some leads have quality problems in the analysed part.")
        if routed:  # a choice of model, not a warning: about half of clean ECGs pass 0.40 mV (the quality check
            # still cautions when wander is bad enough to flag a lead, below)
            ev = (self.route or {}).get("evidence") or {}
            said = (f" (with 2 mV of added wander on PTB-XL: macro AUC {ev['auc_routed']:.2f}, where the standard "
                    f"models fell to {ev['auc_served']:.2f})") if {"auc_routed", "auc_served"} <= set(ev) else ""
            notes = [*notes, f"Baseline wander measured at {routed['value']:.2f} mV, so this ECG was read by models "
                             f"trained with baseline wander{said}."]
        wander = [l for l, issues in q["problems"].items() if "baseline wander" in issues]
        if wander:  # the most harmful damage in gate-vs-harm tests (FINDINGS, 12 Dec 2026), never refused on its own
            cautions.append(f"Baseline wander in {', '.join(wander)}: " + (
                "these models were trained for it, but wander can still shift a reading." if routed else
                "in our tests wander shifted this kind of model's readings more than any other recording problem."))
        swaps = electrode_swaps(part)
        from .reversal import words as reversal_words

        cautions += reversal_words(swaps)
        if q["noise_check"] != "full":
            cautions.append(f"Recorded at {ecg.fs:g} Hz: below 250 Hz the quality check cannot see all noise"
                            + (" (below 100 Hz it cannot check noise at all)." if q["noise_check"] == "none" else "."))
        if scenario != "full":
            what = ("a printout layout (each lead recorded for about 2.5 s, lead II throughout)"
                    if scenario == "print3x4" else f"{len(part.present)} of 12 leads")
            cautions.append(f"Read from {what}"
                            + (f"; on such recordings this model's test macro AUC is {expected:.2f}"
                               f" (all 12 leads: {b['test']['macro_auc']:.2f})." if expected is not None else
                               "; this kind of recording was not evaluated."))
            if not numbers:
                cautions.append("Cut-offs and can't-tell calls were not calibrated for this kind of recording: "
                                "only probabilities are shown.")
        if cautions:
            notes = [*notes, *cautions, "Read these results with extra care."]
        return {"status": "caution" if cautions else "ok", "model": model, "statements": out, "notes": notes,
                "quality": quality, "limitations": limits, "conformal_alpha": self.alpha if calls is not None else None,
                "leads": {"scenario": scenario, "present": list(part.present), "test_macro_auc": expected},
                "routing": routed, "electrode_swaps": swaps}


class Registry:
    """Several bundles served together, best first: each ECG goes to the first bundle that can read it (e.g. the
    large combined model needs a full 12-lead 10 s recording; a shorter one goes to the lighter model; a printout or
    missing leads to the lead-presence-aware one). If none can, the primary declines with its reason.

    A routed bundle (bundle.json "route") is never picked on its own: it reads, instead of the bundle it replaces,
    the ECGs whose route score is above its threshold (wander-trained models for ECGs with baseline wander,
    wander_bundles.py). If the score cannot be measured, the ECG stays with the bundle that would have read it."""

    def __init__(self, bundles: list):
        """bundles: bundle folders or already loaded Diagnosers, best first."""
        import logging

        if not bundles:
            raise ValueError("no model bundles given")
        loaded = [b if isinstance(b, Diagnoser) else Diagnoser(b) for b in bundles]
        self.models = [m for m in loaded if m.route is None]
        if not self.models or loaded[0].route is not None:
            raise ValueError("the primary bundle must not be a routed bundle")
        names = {m.bundle["name"] for m in self.models}
        self.routes: dict[str, Diagnoser] = {}
        for m in loaded:
            if m.route is None:
                continue
            target = m.route["replaces"]
            if target not in names:
                logging.getLogger("cardiosense.models").error(
                    "routed bundle %s replaces %s, which is not loaded: not used", m.bundle["name"], target)
            elif target in self.routes:
                raise ValueError(f"two routed bundles replace {target}")
            else:
                self.routes[target] = m
        self.routed = list(self.routes.values())
        self.primary = self.models[0]
        self.bundle = self.primary.bundle

    def pick(self, ecg: ECG) -> Diagnoser:
        return self.choose(ecg)[0]

    def choose(self, ecg: ECG) -> tuple[Diagnoser, dict | None]:
        """The bundle that reads this ECG, and the routing that sent it there (None if not routed)."""
        base = next((m for m in self.models if m.can_read(ecg) is None), self.primary)
        alt = self.routes.get(base.bundle["name"])
        if alt is None or alt.can_read(ecg) is not None:
            return base, None
        from . import serving

        try:
            value = float(serving.wander_mV(ecg, alt.spec["max_seconds"]))
        except Exception:  # a routing score must never take the reading down
            return base, None
        if not np.isfinite(value) or value <= alt.route["above"]:
            return base, None
        return alt, {"from": base.bundle["name"], "score": alt.route["score"], "value": value,
                     "above": alt.route["above"]}

    def __call__(self, ecg: ECG) -> dict:
        m, routed = self.choose(ecg)
        return m(ecg, routed=routed)
