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


def _scenario_numbers(preds, calibrate, test_y) -> dict:
    """Lead-presence-aware runs also predicted the test fold with leads hidden (masks.EVAL_SCENARIOS): their
    calibrated macro AUC per scenario, so a reading from a partial ECG can say how good such readings are."""
    from . import metrics

    keys = set.intersection(*[{k for k in z.files if k.startswith("test_logits_")} for z in preds])
    out = {}
    for k in sorted(keys):
        p = calibrate(np.mean([z[k] for z in preds], axis=0))
        out[k[len("test_logits_"):]] = {"macro_auc": float(metrics.macro_auc(test_y, p))}
    return out


def lead_scenario(ecg: ECG) -> str:
    """Which evaluated situation an ECG's recorded leads match (masks.EVAL_SCENARIOS), or "other"."""
    present = set(ecg.present)
    cover = np.isfinite(ecg.signal).mean(axis=0)
    if len(present) == 12 and (cover > 0.98).all():
        return "full"
    if len(present) == 12 and cover[LEADS.index("II")] > 0.9 and all(
            0.15 <= c <= 0.40 for j, c in enumerate(cover) if LEADS[j] != "II"):
        return "print3x4"  # each lead for about a quarter of the strip, lead II throughout (rhythm strip)
    if present == {"I", "II", "III", "aVR", "aVL", "aVF"}:
        return "limb6"
    if present == {"I"}:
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
            ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        statements.append({
            "code": c, "name": (names or {}).get(c, c), "threshold": t,
            "test": {"auc": auc, "auc_ci95": ci, "positives": int(yt.sum()), "n": int(len(yt)),
                     **(_at(yt, pt, t) if t is not None else {})},
            "val_positives": int(val_y[:, j].sum()),
        })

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
                 "by_scenario": _scenario_numbers(preds, cal[calibration], test_y) or None},
        "statements": statements, "parity": parity,
        "conformal": {
            "method": "class-conditional split conformal per statement (see conformal.py), fit on PTB-XL fold 9",
            "default_alpha": default_alpha,
            "fits": {str(a): conformal.to_json(conformal.fit(val_p, val_y, a)) for a in conformal_alphas},
            "test": {str(a): conformal.report(test_p, test_y, conformal.fit(val_p, val_y, a))
                     for a in conformal_alphas},
        },
        "limitations": list(limitations or []),
        "model_sha256": _sha256(onnx_path), "model_bytes": onnx_path.stat().st_size,
        "intended_use": INTENDED_USE, "notes": notes,
    }
    (out_dir / BUNDLE_FILE).write_text(json.dumps(bundle, indent=1, allow_nan=False))
    return bundle


CALL_NAMES = {1: "present", 0: "absent", -1: "can't tell"}


def window_quality(ecg: ECG) -> dict:
    """measure.quality() on an ECG at the rate the product judges quality (500 Hz, or as recorded if slower)."""
    from .io.ecg import resample
    from .measure import quality

    fs = 500.0 if ecg.fs >= 250 else ecg.fs
    return quality(resample(ecg, fs) if fs != ecg.fs else ecg.signal, int(round(fs)))


class Diagnoser:
    """Loads a bundle once and diagnoses ECGs with it (onnxruntime, CPU). Thread-safe."""

    def __init__(self, bundle_dir: str | Path):
        import threading

        self.dir = Path(bundle_dir)
        self.bundle = json.loads((self.dir / BUNDLE_FILE).read_text())
        model = self.dir / MODEL_FILE
        if _sha256(model) != self.bundle["model_sha256"]:
            raise RuntimeError(f"{model} does not match its bundle.json (wrong or corrupted file, or a git LFS pointer)")
        if len(self.bundle["statements"]) != len(self.bundle["calibration"]["temperatures"]):
            raise RuntimeError("bundle.json is inconsistent: statements and calibration differ in length")
        self.alpha = self.bundle.get("conformal", {}).get("default_alpha")
        self._model = model
        self._session = None
        self._lock = threading.Lock()

    @property
    def session(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                self._session = ort.InferenceSession(str(self._model), opts, providers=["CPUExecutionProvider"])
        return self._session

    def info(self) -> dict:
        b = self.bundle
        keys = ("name", "version", "task", "arch", "input", "calibration", "threshold_rule", "test", "statements",
                "conformal", "limitations", "intended_use", "notes")
        return {k: b.get(k) for k in keys}

    def __call__(self, ecg: ECG) -> dict:
        """Read one ECG. The quality check runs on exactly the part the model reads (the first max_seconds)."""
        from dataclasses import replace

        b = self.bundle
        model = {"name": b["name"], "version": b["version"]}
        limits = list(b.get("limitations", []))

        def refuse(reason: str, quality: dict | None = None) -> dict:
            return {"status": "refused", "model": model, "reason": reason, "statements": [], "quality": quality,
                    "limitations": limits}

        n = int(round(b["input"]["max_seconds"] * ecg.fs))
        part = replace(ecg, signal=ecg.signal[:n]) if len(ecg.signal) > n else ecg
        if ecg.missing and not b["input"]["accepts_missing"]:
            return refuse(f"This model needs all 12 leads; {', '.join(ecg.missing)} "
                          f"{'is' if len(ecg.missing) == 1 else 'are'} missing.")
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
        p = self.session.run(None, {self.session.get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]
        if len(p) != len(b["statements"]):
            raise RuntimeError(f"the model gives {len(p)} outputs for {len(b['statements'])} statements")
        if not np.isfinite(p).all():
            return refuse("The model could not produce a reading for this recording.", quality)
        calls = None
        if self.alpha is not None:
            from . import conformal

            calls = conformal.predict(p[None], b["conformal"]["fits"][str(self.alpha)])[0]
        out = []
        for j, (s, prob) in enumerate(zip(b["statements"], p)):
            t = s["threshold"]
            out.append({"code": s["code"], "name": s["name"], "probability": float(prob),
                        "call": CALL_NAMES[int(calls[j])] if calls is not None else None,
                        "threshold": t, "flagged": bool(t is not None and prob >= t), "test_auc": s["test"]["auc"]})
        out.sort(key=lambda r: -r["probability"])
        cautions = list(ecg.cautions)
        if q["verdict"] == "usable":
            cautions.append("Some leads have quality problems in the analysed part.")
        if q["noise_check"] == "limited":
            cautions.append(f"Recorded at {ecg.fs:g} Hz: below 250 Hz the quality check cannot see all noise.")
        scenario = lead_scenario(ecg)
        by_sc = (b["test"].get("by_scenario") or {})
        expected = by_sc.get(scenario, {}).get("macro_auc") if scenario != "full" else b["test"]["macro_auc"]
        if scenario != "full":
            cautions.append(f"Read from {len(ecg.present)} of 12 leads"
                            + (f"; on such recordings this model's test macro AUC is {expected:.2f}"
                               f" (all 12 leads: {b['test']['macro_auc']:.2f})." if expected is not None else
                               "; this combination of leads was not evaluated."))
        if cautions:
            notes = [*notes, *cautions, "Read these results with extra care."]
        return {"status": "caution" if cautions else "ok", "model": model, "statements": out, "notes": notes,
                "quality": quality, "limitations": limits, "conformal_alpha": self.alpha,
                "leads": {"scenario": scenario, "present": list(ecg.present), "test_macro_auc": expected}}


class Registry:
    """Several bundles served together: complete 12-lead ECGs go to the first bundle (the primary), ECGs with
    missing leads to the first bundle that accepts them (lead-presence-aware), else to the primary, which declines."""

    def __init__(self, bundles: list):
        """bundles: bundle folders or already loaded Diagnosers, primary first."""
        if not bundles:
            raise ValueError("no model bundles given")
        self.models = [b if isinstance(b, Diagnoser) else Diagnoser(b) for b in bundles]
        self.primary = self.models[0]
        self.bundle = self.primary.bundle

    def pick(self, ecg: ECG) -> Diagnoser:
        if ecg.missing:
            for m in self.models:
                if m.bundle["input"]["accepts_missing"]:
                    return m
        return self.primary

    def __call__(self, ecg: ECG) -> dict:
        return self.pick(ecg)(ecg)
