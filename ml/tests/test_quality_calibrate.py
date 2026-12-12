"""The damage generator must produce exactly the damage it names (the gate calibration depends on it)."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml.quality_calibrate import FS, damage


@pytest.fixture
def clean():
    t = np.arange(5000) / FS
    return np.sin(2 * np.pi * 1.2 * t)[:, None] * np.linspace(0.5, 1.5, 12)[None, :]


def test_white_noise_level(clean):
    y = damage(clean, "white_noise_mV", 0.2, np.random.default_rng(0))
    assert abs(np.std(y - clean) - 0.2) < 0.01


def test_leads_off_count(clean):
    y = damage(clean, "leads_off", 3, np.random.default_rng(1))
    assert int((np.abs(y).max(axis=0) == 0).sum()) == 3


def test_mains_is_50hz(clean):
    d = damage(clean, "mains_50hz_mV", 0.3, np.random.default_rng(2)) - clean
    spec = np.abs(np.fft.rfft(d[:, 0]))
    freqs = np.fft.rfftfreq(len(d), 1 / FS)
    assert abs(freqs[spec.argmax()] - 50) < 0.5 and abs(np.ptp(d[:, 0]) / 2 - 0.3) < 0.02


def test_wander_is_slow_and_sized(clean):
    d = damage(clean, "wander_mV", 2.0, np.random.default_rng(3)) - clean
    freqs = np.fft.rfftfreq(len(d), 1 / FS)
    assert freqs[np.abs(np.fft.rfft(d[:, 0])).argmax()] < 0.5 and abs(np.ptp(d[:, 0]) / 2 - 2.0) < 0.1


def test_emg_bursts_band_and_size(clean):
    d = damage(clean, "emg_burst_mV", 0.2, np.random.default_rng(4)) - clean
    assert (np.abs(d) > 1e-9).mean() < 0.8  # bursts, not continuous
    freqs = np.fft.rfftfreq(len(d), 1 / FS)
    spec = np.abs(np.fft.rfft(d[:, 0]))
    assert 15 < freqs[spec.argmax()] < 160


def test_unknown_damage(clean):
    with pytest.raises(ValueError):
        damage(clean, "nope", 1, np.random.default_rng(0))


def test_highpass_removes_wander_and_keeps_the_ecg():
    from cardiosense_ml.quality_calibrate import highpass

    t = np.arange(1000) / 100
    ecg = np.zeros((1, 1000, 12), np.float32)
    ecg[0, ::80, :] = 1.0  # spikes, like R peaks
    wander = (1.0 * np.sin(2 * np.pi * 0.15 * t))[None, :, None].astype(np.float32)
    out = highpass(ecg + wander)
    assert np.abs(out - highpass(ecg)).max() < 0.25  # most of a 1 mV, 0.15 Hz wander is gone
    assert out.shape == ecg.shape and out.dtype == np.float32
