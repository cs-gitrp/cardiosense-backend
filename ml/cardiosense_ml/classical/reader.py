"""The served classical reader: a checked bundle, the same measurements as in training, calls, and reasons in words.

Needs numpy and onnxruntime only (LightGBM trains it, on Kaggle). Reasons are exact Shapley contributions (trees.py) in
log-odds, so for every finding bias + the sum of all contributions = the log-odds of the probability shown."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .. import conformal, criteria
from ..diagnose import CALL_NAMES, analysed_part
from . import features as F
from . import trees

SECONDS = 10.0  # it was trained on 10-second recordings, as the deep model reads them
TOP, SMALLEST = 3, 0.05  # reasons per finding, and the smallest contribution (log-odds) worth a sentence


def _value(v: float, unit: str) -> float:
    return round(float(v), 2) if unit.startswith("mV") or unit in ("", "times", "Hz") else float(round(float(v)))


class ClassicalReader:
    """Loading checks every file against bundle.json and runs one probe, so a broken bundle fails at start-up."""

    def __init__(self, bundle_dir: str | Path):
        from ..ort_session import ort_session

        self.dir = Path(bundle_dir)
        self.bundle = b = json.loads((self.dir / "bundle.json").read_text(encoding="utf-8"))
        if not b.get("ships"):
            raise RuntimeError("this classical reader did not pass its pre-registered test and must not be served")
        if tuple(b["features"]) != F.NAMES:
            raise RuntimeError("the bundle was trained on other measurements than this code computes")
        for name in ("model.onnx", "trees.npz"):
            if hashlib.sha256((self.dir / name).read_bytes()).hexdigest() != b["files"][name]["sha256"]:
                raise RuntimeError(f"{self.dir / name} does not match its bundle.json (wrong file, or a git LFS pointer)")
        self.codes = [f["code"] for f in b["findings"]]
        self.slope = np.array([f["platt"][0] for f in b["findings"]])
        self.offset = np.array([f["platt"][1] for f in b["findings"]])
        self.fit = b["conformal"]
        self.required = [F.NAMES.index(n) for n in b["required"]]
        self.session = ort_session(self.dir / "model.onnx", threads=1)
        with np.load(self.dir / "trees.npz") as z:
            self.explainer = trees.Explainer({k: z[k] for k in z.files}, len(F.NAMES), len(self.codes))
        raw, p = self.predict(np.zeros(len(F.NAMES), np.float32))
        if len(p) != len(self.codes) or not np.isfinite(raw).all():
            raise RuntimeError("the classical reader's model and bundle.json disagree")

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw, p = self.session.run(None, {"x": np.asarray(x, np.float32)[None]})
        return raw[0], p[0]

    def measure(self, ecg, measurements: dict | None = None, quality: dict | None = None) -> dict:
        """The measurements of the first 10 s. measurements / quality: what the API already computed on the whole
        recording, used as they are when the recording is no longer than that."""
        part = analysed_part(ecg, SECONDS)
        sig, fs = criteria.measurement_signal(part)
        if part is not ecg or measurements is None:
            from ..delineation.measure_learned import measure_learned
            from ..measure import quality as check

            measurements, quality = measure_learned(sig, int(fs)), check(sig, int(fs))
        return F.extract(sig, fs, measurements, quality)

    def __call__(self, ecg, measurements: dict | None = None, quality: dict | None = None) -> dict:
        """{"ok": True, "x", "calls": {code: {"call", "probability"}}} or {"ok": False, "reason"}."""
        m = self.measure(ecg, measurements, quality)
        if not m["ok"]:
            return m
        x = F.vector(m["values"])
        gone = [F.INFO[F.NAMES[j]][0] for j in self.required if np.isnan(x[j])]
        if gone:  # never missing in training: the trees would silently read it as zero
            return {"ok": False, "reason": "a measurement it always needs is missing: " + ", ".join(gone[:3])}
        _, p = self.predict(x)
        c = conformal.spoken(p, conformal.predict(p[None].astype(np.float64), self.fit)[0])
        return {"ok": True, "x": x, "calls": {code: {"call": CALL_NAMES[int(c[j])], "probability": float(p[j])}
                                              for j, code in enumerate(self.codes)}}

    def contributions(self, x: np.ndarray, code: str, turns: np.ndarray | None = None) -> np.ndarray:
        """[features] contributions in log-odds of the calibrated probability."""
        k = self.codes.index(code)
        return self.explainer.explain(self.explainer.turns(x) if turns is None else turns, k) * self.slope[k]

    def reasons(self, x: np.ndarray, codes: list[str]) -> dict[str, list[dict]]:
        """The measurements that moved each finding most, largest first. Measurements of one thing (QT and the two QTc's,
        the parts of one T wave) are added up and shown with the one that moved it most."""
        turns = self.explainer.turns(x)
        return {code: self._words(x, self.contributions(x, code, turns)) for code in codes}

    def _words(self, x: np.ndarray, phi: np.ndarray) -> list[dict]:
        groups: dict[str, list[int]] = {}
        for j in np.flatnonzero(phi):
            groups.setdefault(F.INFO[F.NAMES[j]][2], []).append(int(j))
        total = {g: float(phi[js].sum()) for g, js in groups.items()}
        out = []
        for g in sorted(total, key=lambda g: -abs(total[g]))[:TOP]:
            t = total[g]
            if abs(t) < SMALLEST:
                break
            j = max(groups[g], key=lambda j: phi[j] * np.sign(t))
            name = F.NAMES[j]
            words, unit, _ = F.INFO[name]
            did = "raised" if t > 0 else "lowered"
            row = {"measurement": name, "words": words, "value": None, "unit": unit, "usual": None, "effect": did,
                   "contribution": round(t, 3)}
            if np.isnan(x[j]):
                row["text"] = f"{words}: could not be measured, which {did} it"
            else:
                row["value"] = v = _value(x[j], unit)
                usual = self.bundle["typical"].get(name)
                if usual:
                    row["usual"] = [_value(u, unit) for u in usual]
                row["text"] = f"{words} {v:g}{'' if unit.startswith('%') else ' '}{unit}".rstrip() + f" {did} it"
            out.append(row)
        return out
