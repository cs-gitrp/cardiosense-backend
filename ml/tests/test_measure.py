"""Measurements on simulated 12-lead ECGs with a known heart rate; quality gate on broken signals."""
from __future__ import annotations

import numpy as np
import pytest

nk = pytest.importorskip("neurokit2")

from cardiosense_ml.measure import measure, quality  # noqa: E402


@pytest.fixture(scope="module")
def ecg12():
    sim = nk.ecg_simulate(duration=10, sampling_rate=500, heart_rate=70, method="multileads", random_state=3)
    return sim[["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]].to_numpy()


def test_measure_simulated(ecg12):
    m = measure(ecg12, 500)
    assert m["ok"]
    # the simulator's beats are unrealistically wide, so only rate and ranges are checked here;
    # interval accuracy is validated against GE 12SL on real PTB-XL ECGs (kaggle/job_measure_ptbxlplus.py)
    assert 64 <= m["heart_rate_bpm"] <= 76
    assert m["qrs_ms"] > 0 and -180 <= m["qrs_axis_deg"] <= 180


def test_quality_gate(ecg12):
    assert quality(ecg12, 500)["verdict"] in ("good", "usable")
    broken = ecg12.copy()
    broken[:, :4] = 0.0  # four leads off
    q = quality(broken, 500)
    assert q["verdict"] == "unreadable" and "flat line (lead off?)" in q["problems"]["I"]
    noisy = ecg12 + np.random.default_rng(0).normal(0, 1.0, ecg12.shape)
    assert quality(noisy, 500)["n_leads_with_problems"] >= 6
