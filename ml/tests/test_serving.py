"""Served model inputs: the same functions build bundle numbers and live readings."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml import serving
from cardiosense_ml.io.ecg import ECG, ECGInputError
from test_io import realistic


def _ecg(x, fs=500.0):
    return ECG(signal=np.asarray(x, np.float32), fs=fs, source="t")


def test_scratch_hp_removes_wander_keeps_shape_and_gaps():
    x = realistic(fs=500, seconds=10).astype(np.float64)
    t = np.arange(len(x)) / 500
    wandering = x + (1.5 * np.sin(2 * np.pi * 0.15 * t))[:, None]
    a, _ = serving.scratch_hp(_ecg(x))
    b, _ = serving.scratch_hp(_ecg(wandering))
    assert a.shape == (1000, 12) and np.abs(a - b).max() < 0.25  # most of a 3 mV wander gone
    part = x.copy()
    part[:, 7] = np.nan
    c, _ = serving.scratch_hp(_ecg(part), allow_missing=True)
    assert np.isnan(c[:, 7]).all() and np.isfinite(np.delete(c, 7, axis=1)).all()


def test_ecgfounder_input_matches_training_preprocessing_and_refuses_what_it_cannot_read():
    from cardiosense_ml.data.prepare import ecgfounder_preprocess

    x = realistic(fs=500, seconds=12).astype(np.float64)
    got, notes = serving.ecgfounder(_ecg(x))
    assert got.shape == (5000, 12) and notes == ["The first 10 s of 12 s were analysed."]
    assert np.allclose(got, ecgfounder_preprocess(x[:5000].astype(np.float32), 500), atol=1e-5)
    with pytest.raises(ECGInputError, match="exactly 10 s"):
        serving.ecgfounder(_ecg(x[:4000]))
    gap = x.copy()
    gap[:, 3] = np.nan
    with pytest.raises(ECGInputError, match="all 12 leads"):
        serving.ecgfounder(_ecg(gap))
