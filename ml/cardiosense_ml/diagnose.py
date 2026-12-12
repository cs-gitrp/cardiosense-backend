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
    "NORM": "Normal ECG",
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


def make_bundle(run_dirs: list[str | Path], out_dir: str | Path, *, name: str, version: str,
                names: dict[str, str] | None = None, calibration: str = "temperature_per_label",
                parity_x: np.ndarray | None = None, n_boot: int = 500, notes: str = "") -> dict:
    """Export an ensemble of trained runs as a served bundle.

    run_dirs: runs of one task (each with model.pt and predictions.npz from train.py).
    names: class code -> plain name. parity_x: [n, T, 12] mV at 100 Hz, records to check ONNX against PyTorch.
    """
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
                                       for j in range(len(classes)) if test_y[:, j].sum() > 0]))},
        "statements": statements, "parity": parity,
        "model_sha256": _sha256(onnx_path), "model_bytes": onnx_path.stat().st_size,
        "intended_use": INTENDED_USE, "notes": notes,
    }
    (out_dir / BUNDLE_FILE).write_text(json.dumps(bundle, indent=1))
    return bundle


class Diagnoser:
    """Loads a bundle once and diagnoses ECGs with it (onnxruntime, CPU)."""

    def __init__(self, bundle_dir: str | Path):
        self.dir = Path(bundle_dir)
        self.bundle = json.loads((self.dir / BUNDLE_FILE).read_text())
        model = self.dir / MODEL_FILE
        if _sha256(model) != self.bundle["model_sha256"]:
            raise RuntimeError(f"{model} does not match its bundle.json (wrong or corrupted file)")
        self._model = model
        self._session = None

    @property
    def session(self):
        if self._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._session = ort.InferenceSession(str(self._model), opts, providers=["CPUExecutionProvider"])
        return self._session

    def info(self) -> dict:
        b = self.bundle
        return {k: b[k] for k in ("name", "version", "task", "arch", "input", "calibration", "threshold_rule", "test",
                                  "statements", "intended_use", "notes")}

    def __call__(self, ecg: ECG, quality: dict) -> dict:
        """quality: measure.quality() for this ECG. Returns a status and, when it can read the ECG, the statements."""
        b = self.bundle
        model = {"name": b["name"], "version": b["version"]}
        if quality.get("verdict") == "unreadable":
            return {"status": "refused", "model": model,
                    "reason": "The recording quality is too poor for a reliable reading.", "statements": []}
        if ecg.missing and not b["input"]["accepts_missing"]:
            return {"status": "refused", "model": model,
                    "reason": (f"This model needs all 12 leads; {', '.join(ecg.missing)} "
                               f"{'is' if len(ecg.missing) == 1 else 'are'} missing."), "statements": []}
        try:
            x, notes = model_window(ecg, fs=b["input"]["fs"], max_seconds=b["input"]["max_seconds"],
                                    allow_missing=b["input"]["accepts_missing"])
        except ECGInputError as e:
            return {"status": "refused", "model": model, "reason": str(e), "statements": []}
        if len(x) < b["input"]["min_samples"]:
            return {"status": "refused", "model": model, "statements": [],
                    "reason": f"The recording is shorter than the {b['input']['min_samples'] / b['input']['fs']:g} s "
                              "the model needs."}
        p = self.session.run(None, {self.session.get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]
        if not np.isfinite(p).all():
            raise RuntimeError("the model returned a non-finite probability")
        out = []
        for s, prob in zip(b["statements"], p):
            t = s["threshold"]
            out.append({"code": s["code"], "name": s["name"], "probability": float(prob), "threshold": t,
                        "flagged": bool(t is not None and prob >= t), "test_auc": s["test"]["auc"]})
        out.sort(key=lambda r: -r["probability"])
        caution = quality.get("verdict") == "usable"
        if caution:
            notes = [*notes, "Some leads have quality problems; read these results with extra care."]
        return {"status": "caution" if caution else "ok", "model": model, "statements": out, "notes": notes}
