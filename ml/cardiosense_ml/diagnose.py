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


def _conformal_block(val_p, val_y, test_p, test_y, alphas) -> dict:
    from . import conformal

    fits = {a: conformal.fit(val_p, val_y, a) for a in alphas}
    return {"fits": {str(a): conformal.to_json(f) for a, f in fits.items()},
            "test": {str(a): conformal.report(test_p, test_y, f) for a, f in fits.items()}}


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


# what each conformal call may honestly claim: wrong for at most alpha of the true class, so "likely", not "present"
CALL_NAMES = {1: "likely", 0: "unlikely", -1: "can't tell"}


def window_quality(ecg: ECG) -> dict:
    """measure.quality() on an ECG at the rate the product judges quality (500 Hz, or as recorded if slower)."""
    from .io.ecg import resample
    from .measure import quality

    fs = 500.0 if ecg.fs >= 250 else ecg.fs
    return quality(resample(ecg, fs) if fs != ecg.fs else ecg.signal, int(round(fs)))


class Diagnoser:
    """Loads a bundle once and diagnoses ECGs with it (onnxruntime, CPU). Thread-safe.

    Loading checks the model file against bundle.json and runs one dummy reading, so a broken bundle fails at
    start-up, not on a patient's request."""

    def __init__(self, bundle_dir: str | Path):
        import threading

        self.dir = Path(bundle_dir)
        self.bundle = b = json.loads((self.dir / BUNDLE_FILE).read_text())
        model = self.dir / MODEL_FILE
        if _sha256(model) != b["model_sha256"]:
            raise RuntimeError(f"{model} does not match its bundle.json (wrong or corrupted file, or a git LFS pointer)")
        for key in ("fs", "min_samples", "max_seconds", "accepts_missing"):
            if key not in b["input"]:
                raise RuntimeError(f"bundle.json input lacks {key!r}")
        if len(b["statements"]) != len(b["calibration"]["temperatures"]):
            raise RuntimeError("bundle.json is inconsistent: statements and calibration differ in length")
        self.alpha = b.get("conformal", {}).get("default_alpha")
        self._model = model
        self._session = None
        self._lock = threading.Lock()
        probe = self._run(np.zeros((max(b["input"]["min_samples"], int(b["input"]["fs"] * 10)), 12), np.float32))
        if len(probe) != len(b["statements"]):
            raise RuntimeError(f"the model gives {len(probe)} outputs for {len(b['statements'])} statements")

    @property
    def session(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                self._session = ort.InferenceSession(str(self._model), opts, providers=["CPUExecutionProvider"])
        return self._session

    def _run(self, x: np.ndarray) -> np.ndarray:
        """x: [time, 12] at the bundle's rate -> probabilities."""
        return self.session.run(None, {self.session.get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]

    def info(self) -> dict:
        b = self.bundle
        keys = ("name", "version", "task", "arch", "input", "calibration", "threshold_rule", "test", "statements",
                "conformal", "limitations", "intended_use", "notes")
        return {k: b.get(k) for k in keys}

    def __call__(self, ecg: ECG) -> dict:
        """Read one ECG. The quality check runs on exactly the part the model reads (the first max_seconds)."""
        b = self.bundle
        model = {"name": b["name"], "version": b["version"]}
        limits = list(b.get("limitations", []))

        def refuse(reason: str, quality: dict | None = None) -> dict:
            return {"status": "refused", "model": model, "reason": reason, "statements": [], "quality": quality,
                    "limitations": limits}

        part = analysed_part(ecg, b["input"]["max_seconds"])
        gone = incomplete_leads(part)
        if gone and not b["input"]["accepts_missing"]:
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
            x, notes = model_window(ecg, fs=b["input"]["fs"], max_seconds=b["input"]["max_seconds"],
                                    allow_missing=b["input"]["accepts_missing"])
        except ECGInputError as e:
            return refuse(str(e), quality)
        if len(x) < b["input"]["min_samples"]:
            return refuse(f"The recording is shorter than the {b['input']['min_samples'] / b['input']['fs']:g} s "
                          "the model needs.", quality)
        finite = np.isfinite(x)
        if not finite.any() or (not b["input"]["accepts_missing"] and not finite.all()):
            return refuse("Part of the analysed signal is not valid numbers.", quality)
        p = self._run(x)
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

            calls = conformal.predict(p[None], conf["fits"][str(self.alpha)])[0]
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
        wander = [l for l, issues in q["problems"].items() if "baseline wander" in issues]
        if wander:  # the most harmful damage in gate-vs-harm tests (FINDINGS, 12 Dec 2026), never refused on its own
            cautions.append(f"Baseline wander in {', '.join(wander)}: in our tests wander shifted this kind of "
                            "model's readings more than any other recording problem.")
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
                "leads": {"scenario": scenario, "present": list(part.present), "test_macro_auc": expected}}


class Registry:
    """Several bundles served together: ECGs whose analysed part has all 12 leads recorded throughout go to the
    first bundle (the primary); others (missing or partly recorded leads, e.g. a printout) to the first bundle that
    accepts them (lead-presence-aware), else to the primary, which declines with the reason."""

    def __init__(self, bundles: list):
        """bundles: bundle folders or already loaded Diagnosers, primary first."""
        if not bundles:
            raise ValueError("no model bundles given")
        self.models = [b if isinstance(b, Diagnoser) else Diagnoser(b) for b in bundles]
        self.primary = self.models[0]
        self.bundle = self.primary.bundle

    def pick(self, ecg: ECG) -> Diagnoser:
        if incomplete_leads(analysed_part(ecg, self.primary.bundle["input"]["max_seconds"])):
            for m in self.models:
                if m.bundle["input"]["accepts_missing"]:
                    return m
        return self.primary

    def __call__(self, ecg: ECG) -> dict:
        return self.pick(ecg)(ecg)
