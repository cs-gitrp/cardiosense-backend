"""The pre-registered rule for wander routing on the combined bundle (wander_bundles.decide_combined)."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml import wander_bundles as wb

L = len(wb.LEVELS)


def _case(n=600, c=4, served_harm=(0, 0.3, 0.6, 1.2, 2.0), cand_harm=(0.05, 0.06, 0.07, 0.08, 0.1), seed=0):
    """Labels, and served / candidate probabilities [levels, n, c] whose separation shrinks with each harm; wander
    scores [n, levels] rising with the level (clean ones spread 0.1-0.8 mV)."""
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < 0.3).astype(int)
    noise = rng.normal(0, 1, (n, c))
    prob = lambda harm: np.stack([1 / (1 + np.exp(-(y * (2.5 - h) + noise - 1))) for h in harm])
    w = np.stack([rng.uniform(0.1, 0.8, n) + lv for lv in wb.LEVELS], axis=1)
    return y, prob(served_harm), prob(cand_harm), w


def test_routing_is_not_needed_when_the_served_model_holds_up():
    y, ps, pc, w = _case(served_harm=(0, 0, 0.001, 0.002, 0.01))
    r = wb.decide_combined(y, ps, pc, w, y, ps, pc, w, n_boot=50)
    assert r["needed"] is False and r["adopt"] is False and r["tau_mV"] is None
    assert r["served_drop"][wb.LEVELS.index(2.0)] < wb.NEEDED_DROP_2MV


def test_routing_is_adopted_when_it_keeps_clean_ecgs_and_halves_the_harm():
    y9, ps9, pc9, w9 = _case(seed=1)
    y10, ps10, pc10, w10 = _case(seed=2)
    r = wb.decide_combined(y9, ps9, pc9, w9, y10, ps10, pc10, w10, n_boot=100)
    assert r["needed"] and r["adopt"], r["rule"]
    assert r["tau_mV"] == min(s["tau_mV"] for s in r["tau_sweep_fold9"]
                              if s["clean_auc_fold9"] >= r["served_fold9_clean"] - 0.001)
    assert r["routed_share_fold10"][wb.LEVELS.index(2.0)] == 1.0  # every 2 mV ECG scores above any clean tau


def test_routing_is_refused_when_the_candidate_costs_clean_ecgs():
    """Candidate much worse on clean ECGs: tau goes up until nothing clean is routed (or none qualifies); either
    way the harm cannot halve or the clean check fails, so it is not adopted."""
    y9, ps9, pc9, w9 = _case(seed=1, cand_harm=(1.5, 1.5, 1.5, 1.5, 1.5))
    y10, ps10, pc10, w10 = _case(seed=2, cand_harm=(1.5, 1.5, 1.5, 1.5, 1.5))
    r = wb.decide_combined(y9, ps9, pc9, w9, y10, ps10, pc10, w10, n_boot=100)
    assert r["needed"] and not r["adopt"]


def test_routed_mixes_per_ecg_and_level():
    served = np.zeros((L, 3, 2))
    cand = np.ones((L, 3, 2))
    w = np.array([[0.1] * L, [0.5] * L, [0.9] * L])
    p, share = wb._routed(served, cand, w, 0.5)
    assert p[:, 2].min() == 1 and p[:, :2].max() == 0  # only the ECG above 0.5 (strictly) is routed
    assert share == pytest.approx([1 / 3] * L)


def test_calls_under_wander_use_the_fit_of_the_bundle_that_reads():
    from cardiosense_ml import conformal

    y, ps, pc, w = _case(n=400, seed=3)
    fs, fc = conformal.fit(ps[0], y, 0.1, 0.005), conformal.fit(pc[0], y, 0.1, 0.005)
    rows = wb.calls_under_wander(y, ps, pc, fs, fc, w, tau=-1.0)  # everything routed
    for k in range(L):
        alone = conformal.record_report(pc[k], y, fc)
        assert rows["routed"][k]["wrong_likely_per_record"] == pytest.approx(alone["wrong_likely_per_record"])
        assert rows["served"][k] == conformal.record_report(ps[k], y, fs)
