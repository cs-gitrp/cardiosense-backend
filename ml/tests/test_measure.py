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


def test_single_lead_recording(ecg12):
    """A watch ECG (lead I only): quality judged on that lead, heart rate measured, no axis invented."""
    one = np.full_like(ecg12, np.nan)
    one[:, 0] = ecg12[:, 0]
    q = quality(one, 500)
    assert q["verdict"] in ("good", "usable") and len(q["not_recorded"]) == 11 and "II" not in q["problems"]
    m = measure(one, 500)
    assert m["ok"] and 64 <= m["heart_rate_bpm"] <= 76 and m["qrs_axis_deg"] is None and m["leads_used"] == ["I"]
    flat = one.copy()
    flat[:, 0] = 0.0
    assert quality(flat, 500)["verdict"] == "unreadable"


def test_twelve_lead_thresholds_unchanged(ecg12):
    """Same verdicts as the validated version: 2 leads off -> not refused, 3 leads off -> refused."""
    two, three = ecg12.copy(), ecg12.copy()
    two[:, :2] = 0.0
    three[:, :3] = 0.0
    assert quality(two, 500)["verdict"] == "usable"
    assert quality(three, 500)["verdict"] == "unreadable"


def test_defaults_are_the_validated_settings():
    """The defaults the product uses must be exactly the settings validated against 12SL."""
    import json
    import pathlib

    from cardiosense_ml.measure import DEFAULT_PARAMS

    chosen = json.loads((pathlib.Path(__file__).parents[1] / "results" / "measurements_vs_12sl.json").read_text())["chosen_params"]
    assert {k: DEFAULT_PARAMS[k] for k in chosen} == chosen


def test_plausibility_flags():
    from cardiosense_ml.measure import plausibility

    assert plausibility({"heart_rate_bpm": 70, "pr_ms": 160, "qrs_ms": 90, "qtc_bazett_ms": 420}) == []
    assert plausibility({"heart_rate_bpm": 70, "pr_ms": float("nan"), "qrs_ms": 216, "qtc_bazett_ms": 420}) == ["qrs_ms"]
    assert set(plausibility({"heart_rate_bpm": 300, "qrs_ms": 40})) == {"heart_rate_bpm", "qrs_ms"}


def test_quality_judges_printout_leads_on_their_stretches():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_io import realistic

    from cardiosense_ml.measure import quality

    x = realistic(fs=500, seconds=10).astype(float)
    printout = np.full_like(x, np.nan)
    for j in range(12):
        q = j // 3
        printout[q * 1250:(q + 1) * 1250, j] = x[q * 1250:(q + 1) * 1250, j]
    printout[:, 1] = x[:, 1]
    r = quality(printout, 500)
    assert r["verdict"] == "good" and len(r["partly_recorded"]) == 11 and r["not_recorded"] == []
    flat = printout.copy()
    flat[2500:3750, 6] = 0.0  # V1's stretch is flat: the lead is off
    assert "flat line (lead off?)" in quality(flat, 500)["problems"]["V1"]
    drop = x.copy()
    drop[1000:1010, 2] = np.nan  # a brief dropout inside a lead is still missing samples
    assert quality(drop, 500)["problems"]["III"] == ["missing samples"]
    frag = printout.copy()
    frag[4000:4100, 0] = x[4000:4100, 0]  # a 0.2 s fragment beside lead I's stretch
    assert "missing samples" in quality(frag, 500)["problems"]["I"]
    hole = x.copy()
    hole[2000:2750, 4] = np.nan  # a 1.5 s hole in a lead recorded on both sides: not a layout
    assert quality(hole, 500)["problems"]["aVL"] == ["missing samples"]
    little = x.copy()
    little[600:, 0] = np.nan  # only 1.2 s recorded
    assert quality(little, 500)["problems"]["I"] == ["missing samples"]


def test_quality_at_very_low_sampling_rates():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_io import realistic

    from cardiosense_ml.measure import quality

    for fs in (50, 60, 80, 100):
        r = quality(realistic(fs=fs, seconds=10).astype(float), fs)
        assert r["verdict"] in ("good", "usable") and r["noise_check"] == ("none" if fs < 100 else "limited"), (fs, r)
