"""The classical reader's measurements: one code path with the criteria, missing means missing, words for every one."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml import criteria
from cardiosense_ml.classical import features as F
from cardiosense_ml.delineation.measure_learned import measure_learned
from cardiosense_ml.measure import LEADS, quality

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
NAMES = [s["name"] for s in json.loads((SAMPLES / "index.json").read_text())]


@lru_cache(maxsize=None)
def demo(name: str):
    from cardiosense_ml.io.readers import read_ecg

    h = SAMPLES / f"{name}.hea"
    ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
    sig, fs = criteria.measurement_signal(ecg)
    return sig, fs, measure_learned(sig, int(fs)), quality(sig, int(fs))


def test_every_measurement_has_words_and_a_fixed_place():
    assert len(F.NAMES) == len(set(F.NAMES)) == 293
    assert all(words and group for words, _, group in F.INFO.values())
    assert not any(k in n for n in F.NAMES for k in ("age", "sex", "noise", "wander"))


@pytest.mark.parametrize("name", NAMES)
def test_the_demo_ecgs_are_measured_with_the_criteria_s_own_morphology(name):
    sig, fs, m, q = demo(name)
    r = F.extract(sig, fs, m, q)
    assert r["ok"] and tuple(r["values"]) == F.NAMES
    leads = criteria.morphology(sig, fs, m, q)["leads"]
    for lead in LEADS:
        for key in ("q_ms", "r_mv", "s_mv", "st60_mv", "t_mv", "qrs_p2p_mv"):
            ours = r["values"][F._lead_key(key, lead)]
            assert np.isnan(ours) if leads[lead] is None else ours == leads[lead][key]
    v = F.vector(r["values"])
    assert v.dtype == np.float32 and v.shape == (293,) and not np.isinf(v).any() and np.isfinite(v).mean() > 0.9


def test_the_values_say_what_the_demo_ecgs_show():
    v = {n.split("_", 1)[1]: F.extract(*demo(n))["values"] for n in NAMES}
    assert v["norm"]["p_waves_pct"] > 95 > 10 > v["afib"]["p_waves_pct"]
    assert np.isnan(v["afib"]["pr_ms"]) and np.isnan(v["afib"]["p_axis_deg"])
    assert v["afib"]["atrial_rms_II_mv"] > v["norm"]["atrial_rms_II_mv"] and v["afib"]["rr_cv_pct"] > v["norm"]["rr_cv_pct"]
    assert v["pvc"]["odd_beats"] >= 1 and v["norm"]["odd_beats"] == 0
    assert v["clbbb"]["qrs_ms"] > 120 and v["clbbb"]["qrs_t_spatial_deg"] > 150 > v["norm"]["qrs_t_spatial_deg"]
    assert v["crbbb"]["transition_lead"] == 1 and v["imi"]["q_inferior_ms"] > 30


def test_a_lead_that_is_off_is_missing_not_zero():
    sig, fs, _, _ = demo("ptbxl00057_norm")
    x = sig.copy()
    x[:, LEADS.index("V3")] = 0.0
    r = F.extract(x, fs, measure_learned(x, int(fs)), quality(x, int(fs)))
    assert r["ok"]
    assert all(np.isnan(r["values"][n]) for n in F.NAMES if "_V3_" in n and "V1" not in n)
    assert np.isnan(r["values"]["cornell_mv"]) and np.isnan(r["values"]["transition_lead"])
    assert np.isfinite(r["values"]["r_V5_mv"])


def test_it_says_why_when_it_cannot_measure():
    sig, fs, m, q = demo("ptbxl00057_norm")
    assert "250 Hz" in F.extract(sig[::5], 100, m, q)["reason"]
    assert F.extract(sig, fs, {"ok": False, "reason": "no reliable heartbeats found"}, q) == {
        "ok": False, "reason": "no reliable heartbeats found"}
    assert "QRS" in F.extract(sig, fs, {**m, "check": ["qrs_ms"]}, q)["reason"]
    v = F.extract(sig, fs, {**m, "check": ["pr_ms", "qtc_bazett_ms"]}, q)["values"]
    assert np.isnan(v["pr_ms"]) and np.isnan(v["qt_ms"]) and np.isnan(v["qtc_fridericia_ms"]) and np.isfinite(v["qrs_ms"])
