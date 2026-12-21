"""Doubtful numbers never become findings, and impossible ones never become numbers."""
import numpy as np

from cardiosense_ml.delineation import BOUNDARIES
from cardiosense_ml.delineation.measure_learned import learned_intervals
from cardiosense_ml.measure import plausibility
from cardiosense_ml.measured_findings import findings


def _decoded(**at):
    pos = {b: 0.0 for b in BOUNDARIES} | {"p_on": 60.0, "qrs_on": 140.0, "qrs_off": 190.0, "t_off": 340.0} | at
    return {"pos": pos, "spread": {b: 1.0 for b in BOUNDARIES}, "p_present": 0.9}


def test_boundaries_in_the_wrong_order_are_no_measurement():
    ok, _ = learned_intervals(_decoded())
    assert ok["qrs_ms"] > 0 and ok["qt_ms"] > ok["qrs_ms"]
    v, _ = learned_intervals(_decoded(qrs_off=100.0))  # once shown as "QRS -292 ms"
    assert np.isnan(v["qrs_ms"]) and np.isnan(v["qt_ms"])
    v, _ = learned_intervals(_decoded(t_off=180.0))
    assert v["qrs_ms"] == ok["qrs_ms"] and np.isnan(v["qt_ms"])


def test_no_finding_rests_on_a_value_marked_to_check():
    m = {"ok": True, "heart_rate_bpm": 300.0, "pr_ms": 390.0, "qrs_ms": 260.0, "qtc_bazett_ms": 700.0, "qtc_fridericia_ms": 54.0}
    m["check"] = plausibility(m)
    assert set(m["check"]) == {"heart_rate_bpm", "pr_ms", "qrs_ms", "qtc_bazett_ms", "qtc_fridericia_ms"}
    assert findings(m) == []
    assert [f["code"] for f in findings({**m, "check": [], "pr_ms": 220.0})][0] == "1AVB"


def test_real_values_still_give_their_findings():
    m = {"ok": True, "heart_rate_bpm": 110.0, "pr_ms": 240.0, "qrs_ms": 140.0, "qtc_bazett_ms": 480.0, "qtc_fridericia_ms": 440.0}
    m["check"] = plausibility(m)
    assert m["check"] == [] and [f["code"] for f in findings(m)] == ["1AVB", "TACHY", "WIDEQRS", "LNGQTc"]
