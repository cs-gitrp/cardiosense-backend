"""Limb-electrode reversal checks."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml import reversal
from cardiosense_ml.measure import LEADS
from test_io import realistic


def test_swaps_follow_the_electrode_algebra():
    rng = np.random.default_rng(0)
    ra, la, ll = rng.normal(size=(3, 50))
    lim = {"I": la - ra, "II": ll - ra, "III": ll - la, "aVR": ra - (la + ll) / 2, "aVL": la - (ra + ll) / 2,
           "aVF": ll - (ra + la) / 2}
    sig = np.zeros((50, 12))
    for l, v in lim.items():
        sig[:, LEADS.index(l)] = v
    sig[:, 6:] = rng.normal(size=(50, 6))
    for kind, (a, b) in {"LA-RA": ("la", "ra"), "RA-LL": ("ra", "ll"), "LA-LL": ("la", "ll")}.items():
        e = {"ra": ra, "la": la, "ll": ll}
        e[a], e[b] = e[b], e[a]
        want = {"I": e["la"] - e["ra"], "II": e["ll"] - e["ra"], "III": e["ll"] - e["la"],
                "aVR": e["ra"] - (e["la"] + e["ll"]) / 2, "aVL": e["la"] - (e["ra"] + e["ll"]) / 2,
                "aVF": e["ll"] - (e["ra"] + e["la"]) / 2}
        got = reversal.swap(sig, kind)
        for l, v in want.items():
            assert np.allclose(got[:, LEADS.index(l)], v), (kind, l)
        assert np.array_equal(got[:, 6:], sig[:, 6:])  # chest leads unchanged


def test_detects_arm_swap_and_arm_leg_swap_only():
    x = realistic(fs=500, seconds=10).astype(float)
    assert reversal.check(x) == []
    la_ra = reversal.check(reversal.swap(x, "LA-RA"))
    assert len(la_ra) == 1 and "left and right arm" in la_ra[0]
    ra_ll = reversal.check(reversal.swap(x, "RA-LL"))
    assert any("right arm and left leg" in m for m in ra_ll)
    assert reversal.check(reversal.swap(x, "LA-LL")) == []  # not detectable this way, by design


def test_missing_leads_or_no_beats_never_fire():
    x = realistic(fs=500, seconds=10).astype(float)
    swapped = reversal.swap(x, "LA-RA")
    f = reversal.features(swapped)
    assert f["I"]["p_mv"] < 0 and f["aVR"]["qrs_mv"] > 0
    gap = swapped.copy()
    gap[:, LEADS.index("aVR")] = np.nan
    assert reversal.check(gap) == []
    assert reversal.check(np.zeros((5000, 12))) == []  # no beats: cannot tell, says nothing


def test_thresholds_match_the_validation_report():
    import json
    from pathlib import Path

    rep = Path(__file__).resolve().parents[1] / "results" / "lead_reversal.json"
    if not rep.exists():
        pytest.skip("validation report not produced yet")
    assert json.loads(rep.read_text())["chosen"] == reversal.DEFAULT_THRESHOLDS


def _demo(name):
    from pathlib import Path

    from cardiosense_ml.io.readers import read_ecg

    hea = Path(__file__).resolve().parents[1] / "samples" / f"{name}.hea"
    e = read_ecg({hea.name: hea.read_bytes(), hea.with_suffix(".dat").name: hea.with_suffix(".dat").read_bytes()})
    return e.signal.astype(float)


def test_real_demo_ecgs_raise_no_false_alarm_and_arm_swaps_are_caught():
    """Real PTB-XL records with correct electrodes. ptbxl00172 (RBBB + LAFB) once put the QRS onset inside the P wave
    and raised a false arm-swap warning."""
    import json
    from pathlib import Path

    index = json.loads((Path(__file__).resolve().parents[1] / "samples" / "index.json").read_text())
    for s in index:
        x = _demo(s["name"])
        assert reversal.check(x) == [], s["name"]
    for name in ("ptbxl00057_norm", "ptbxl00172_crbbb", "ptbxl01391_imi"):  # sinus rhythm
        assert any("left and right arm" in m for m in reversal.check(reversal.swap(_demo(name), "LA-RA"))), name


def test_beats_too_close_to_the_ends_give_no_answer(monkeypatch):
    import cardiosense_ml.reversal as rv

    monkeypatch.setattr(rv, "_r_peaks", lambda lead, fs: np.array([20, 100, 4990]))
    assert rv.features(realistic(fs=500, seconds=10).astype(float)) is None
