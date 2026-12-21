"""Votes and agreement as pre-registered, and the statistics of what agreement was worth, on made-up calls."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml.classical import council as C

Y, N, O = C.YES, C.NO, C.NONE


@pytest.mark.parametrize("votes,want", [
    ((Y, Y, Y), "agree"), ((N, N, N), "agree"), ((Y, Y, O), "agree"), ((O, N, N), "agree"),
    ((Y, N, O), "disagree"), ((Y, Y, N), "disagree"), ((O, N, Y), "disagree"),
    ((Y, O, O), "can't tell"), ((O, O, O), "can't tell"), ((O, O, N), "can't tell")])
def test_agreement(votes, want):
    assert C.AGREEMENT_NAMES[int(C.agreement(votes))] == want


def test_a_rule_votes_only_where_it_earned_it():
    y = np.r_[np.ones(20), np.zeros(80)].astype(int)
    v = np.zeros(100, int)
    v[:4], v[80] = 1, 1  # right 4 times in 5, but finds 4 of 20: "met" counts, "not met" does not
    c = C.rule_counts(v, y)
    assert (c["met_counts"], c["not_met_counts"]) == (True, False) and c["fold9"] == {
        "met": 5, "positives": 20, "ppv": 0.8, "sensitivity": 0.2}
    assert C.rule_vote(np.array([1, 0, -1]), c).tolist() == [Y, O, O]
    v[:] = 1  # always met: finds everything, rarely right
    c = C.rule_counts(v, y)
    assert C.rule_vote(np.array([1, 0, -1]), c).tolist() == [O, N, O]
    assert C.rule_vote(np.array([1, 0]), None).tolist() == [O, O]
    v[:] = 0
    v[:4] = 1  # always right, but met fewer than 5 times
    assert C.rule_counts(v, y)["met_counts"] is False


def _world(informative: bool, n=3000, k=4, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, k)) < 0.3).astype(int)
    noisy = lambda e: np.where(rng.random((n, k)) < e, 1 - y, y)
    model = noisy(0.1)
    classical = noisy(0.1) if informative else rng.integers(0, 2, (n, k))
    p = np.where(model == 1, 0.6 + 0.4 * rng.random((n, k)), 0.4 * rng.random((n, k)))
    return dict(codes=list("abcd"), model=model, classical=classical, rules=np.full((n, k), O), y=y, p=p,
                patients=np.arange(n) // 2, n_boot=200)


def test_it_finds_information_where_there_is_some_and_none_where_there_is_none():
    r = C.analyse(**_world(True))
    assert r["model_likely"]["carries_information"] and r["model_unlikely"]["carries_information"]
    assert r["patients"] == 1500 and r["model_likely"]["agree"]["n"] + r["model_likely"]["disagree"]["n"] == r["model_likely"]["all"]["n"]
    assert r["beyond_probability"]["likely"]["disagree"]["ci95"][1] < 0 and r["abstention_experiment"]["recommended"]
    r = C.analyse(**_world(False))
    assert not r["model_likely"]["carries_information"] and not r["model_unlikely"]["carries_information"]
    assert not r["abstention_experiment"]["recommended"]
    assert abs(r["model_likely"]["difference_agree_minus_disagree"]["value"]) < 0.06


def test_the_baseline_gives_up_as_many_calls_per_finding():
    w = _world(True)
    e = C.abstention_experiment(w["model"], C.agreement([w["model"], w["classical"], w["rules"]]), w["y"], w["p"],
                                C.patient_weights(w["patients"], 60))
    for k in ("by_disagreement", "by_low_probability"):
        assert e[k]["wrong_removed"] + e[k]["right_lost"] == e["given_up"]


def test_patients_are_resampled_whole():
    w = C.patient_weights(np.array([7, 7, 3, 9, 9, 9]), 50)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 5]).all() and (w[:, [0, 2, 3]].sum(1) == 3).all()
