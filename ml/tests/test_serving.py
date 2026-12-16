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


def test_wander_score_tracks_added_wander_and_ignores_the_ecg_itself():
    x = realistic(fs=500, seconds=10).astype(np.float64)
    t = np.arange(len(x)) / 500
    clean = serving.wander_score(x, 500.0)
    for amp in (0.5, 1.0, 2.0):
        w = serving.wander_score(x + (amp * np.sin(2 * np.pi * 0.25 * t))[:, None], 500.0)
        assert abs(w - 2 * amp) < 0.35 * 2 * amp, (amp, w)  # about the peak-to-peak of the added wander
    assert clean < 0.3  # QRS spikes alone barely register below 0.5 Hz


def test_wander_mv_reads_the_analysed_part_at_500_hz():
    from cardiosense_ml.io.ecg import resample

    x = realistic(fs=500, seconds=20, seed=3).astype(np.float64)
    t = np.arange(len(x)) / 500
    late = x.copy()
    late[5000:] += (3.0 * np.sin(2 * np.pi * 0.25 * t[5000:]))[:, None]  # wander only after the first 10 s
    assert serving.wander_mV(_ecg(x)) == pytest.approx(serving.wander_score(x[:5000], 500.0))
    assert serving.wander_mV(_ecg(late)) == pytest.approx(serving.wander_mV(_ecg(x)))  # never read: never counted
    wav = x + (1.0 * np.sin(2 * np.pi * 0.25 * t))[:, None]
    at500 = serving.wander_mV(_ecg(wav))
    e250 = _ecg(wav)
    at250 = serving.wander_mV(_ecg(resample(e250, 250.0), fs=250.0))
    assert abs(at500 - 2.0) < 0.5 and at250 == pytest.approx(at500, abs=0.05)  # the same score at another rate
