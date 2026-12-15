"""Measurement-defined findings: definitions applied exactly, with the value and definition stated."""
from __future__ import annotations

from cardiosense_ml.measured_findings import findings


def _codes(m, sex=None):
    return {f["code"]: f for f in findings(m, sex)}


def test_definitions_and_boundaries():
    base = {"ok": True, "heart_rate_bpm": 72.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qtc_bazett_ms": 420.0,
            "delineation": {"p_waves_probability": 0.95}}
    assert _codes(base) == {}
    assert "1AVB" in _codes({**base, "pr_ms": 236.0}) and "1AVB" not in _codes({**base, "pr_ms": 200.0})
    assert "1AVB" not in _codes({**base, "pr_ms": 236.0, "delineation": {"p_waves_probability": 0.2}})  # no P waves
    assert "TACHY" in _codes({**base, "heart_rate_bpm": 101}) and "TACHY" not in _codes({**base, "heart_rate_bpm": 100})
    b = _codes({**base, "heart_rate_bpm": 55})["BRADY"]
    assert "not < 50" in b["definition"] and "also < 50" in _codes({**base, "heart_rate_bpm": 45})["BRADY"]["definition"]
    assert "WIDEQRS" in _codes({**base, "qrs_ms": 120.0}) and "WIDEQRS" not in _codes({**base, "qrs_ms": 119.0})


def test_qtc_limits_by_sex_and_bazett_caveat():
    base = {"ok": True, "heart_rate_bpm": 72.0, "qtc_bazett_ms": 455.0}
    assert "LNGQTc" in _codes(base, "m") and "LNGQTc" not in _codes(base, "f") and "LNGQTc" not in _codes(base)
    fast = _codes({**base, "heart_rate_bpm": 120.0, "qtc_bazett_ms": 470.0})["LNGQTc"]
    assert "over-corrects" in fast["caveat"]


def test_missing_or_failed_measurements_give_nothing():
    assert findings({"ok": False}) == [] and findings({}) == []
    assert findings({"ok": True, "heart_rate_bpm": float("nan"), "pr_ms": None}) == []
