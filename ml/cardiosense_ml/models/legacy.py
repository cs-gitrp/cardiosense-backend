"""The original CardioSense ECG branch (Notebook 08b CNN + Notebook 09 Platt scaling).

Kept as the first baseline. Its Platt coefficients were read once from
cardiosense_pipeline.pkl and stored in registry/legacy-cnn-v1/calibration.json,
so loading it no longer needs the pickle and its __main__ injection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.ptbxl import zscore_per_record

REGISTRY = Path(__file__).resolve().parents[2] / "registry" / "legacy-cnn-v1"


@dataclass
class LegacyCNN:
    model: object
    coef: float
    intercept: float

    @classmethod
    def load(cls, model_path: str | Path | None = None, registry: str | Path = REGISTRY) -> "LegacyCNN":
        import tensorflow as tf

        registry = Path(registry)
        card = json.loads((registry / "calibration.json").read_text())
        model_path = Path(model_path) if model_path else registry / card["model_file"]
        return cls(tf.keras.models.load_model(model_path, compile=False), card["coef"], card["intercept"])

    def raw(self, signals_mv: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Uncalibrated sigmoid output. Input: mV signals [n, 1000, 12] at 100 Hz."""
        x = zscore_per_record(signals_mv)
        return np.asarray(self.model.predict(x, batch_size=batch_size, verbose=0)).ravel()

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.coef * np.asarray(raw) + self.intercept)))

    def predict(self, signals_mv: np.ndarray) -> np.ndarray:
        return self.calibrate(self.raw(signals_mv))
