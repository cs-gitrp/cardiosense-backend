"""Class-conditional conformal calls: the coverage guarantee must hold, and edge cases must stay honest."""
from __future__ import annotations

import math

import numpy as np
import pytest

from cardiosense_ml import conformal as cf


def test_quantile_rank_and_too_few_records():
    s = np.arange(1, 10) / 10  # 9 scores
    assert cf._quantile(s, 0.1) == pytest.approx(0.9)  # ceil(10 * 0.9) = 9th smallest
    assert cf._quantile(s, 0.5) == pytest.approx(0.5)  # ceil(10 * 0.5) = 5th
    assert cf._quantile(s[:8], 0.1) == math.inf  # needs n >= 9 for alpha 0.1
    assert cf._quantile(np.array([]), 0.1) == math.inf


def _draw(rng, n, prev=0.2):
    y = rng.random((n, 1)) < prev
    logit = np.where(y, 1.0, -1.0) + rng.normal(0, 1.3, (n, 1))
    return 1 / (1 + np.exp(-logit)), y


def test_class_conditional_coverage_holds():
    rng = np.random.default_rng(0)
    alpha, cov_pos, cov_neg, unsure = 0.1, [], [], []
    for _ in range(300):
        pv, yv = _draw(rng, 400)
        pt, yt = _draw(rng, 400)
        cal = cf.fit(pv, yv, alpha)
        r = cf.report(pt, yt, cal)[0]
        cov_pos.append(r["coverage_pos"])
        cov_neg.append(r["coverage_neg"])
        unsure.append(r["unsure_rate"])
    # expected coverage is in [1 - alpha, 1 - alpha + 1/(n_class + 1)]; averaged over 300 trials the noise is small
    assert 1 - alpha - 0.01 <= np.mean(cov_pos) <= 1 - alpha + 1 / 81 + 0.01
    assert 1 - alpha - 0.01 <= np.mean(cov_neg) <= 1 - alpha + 1 / 321 + 0.01
    assert 0.05 < np.mean(unsure) < 0.95  # an overlapping problem: some can't-tell, not all


def test_separable_scores_are_all_decided_correctly():
    y = np.r_[np.ones(50), np.zeros(150)].astype(bool)[:, None]
    p = np.where(y, 0.9, 0.1) + np.linspace(-0.05, 0.05, 200)[:, None]
    cal = cf.fit(p, y, 0.1)
    calls = cf.predict(p, cal)
    r = cf.report(p, y, cal)[0]
    assert r["empty_sets"] > 0  # about alpha of each class falls outside its own set, even here...
    assert (calls[y] == cf.PRESENT).all() and (calls[~y] == cf.ABSENT).all()  # ...and gets the nearer label
    assert r["unsure_rate"] == 0 and r["decided_accuracy"] == 1


def test_uninformative_scores_never_decide_confidently():
    rng = np.random.default_rng(1)
    y = rng.random((2000, 1)) < 0.3
    p = rng.random((2000, 1))  # unrelated to y
    cal = cf.fit(p[:1000], y[:1000], 0.1)
    r = cf.report(p[1000:], y[1000:], cal)[0]
    assert r["unsure_rate"] > 0.75


def test_rare_statement_is_never_ruled_out():
    y = np.zeros((500, 2), bool)
    y[:5, 0] = True  # 5 positives: too few for alpha 0.1
    y[:100, 1] = True
    p = np.where(y, 0.8, 0.2)
    cal = cf.fit(p, y, 0.1)
    assert cal["q_pos"][0] == math.inf and math.isfinite(cal["q_pos"][1])
    calls = cf.predict(np.array([[0.0, 0.0], [0.99, 0.99]]), cal)
    assert calls[0, 0] == cf.UNSURE and calls[0, 1] == cf.ABSENT  # can't rule out the rare one, even at p = 0
    assert calls[1, 0] == cf.PRESENT


def test_per_label_alpha_and_bad_alpha():
    rng = np.random.default_rng(2)
    p, y = _draw(rng, 600)
    p2, y2 = np.hstack([p, p]), np.hstack([y, y])
    cal = cf.fit(p2, y2, [0.05, 0.3])
    assert cal["q_pos"][0] >= cal["q_pos"][1] and cal["q_neg"][0] >= cal["q_neg"][1]  # stricter alpha, wider sets
    for bad in (0, 1, -0.1, [0.1, 1.2]):
        with pytest.raises(ValueError):
            cf.fit(p2, y2, bad)


def test_empty_sets_count_as_not_covered():
    cal = {"q_pos": [0.2], "q_neg": [0.2]}  # present if p >= 0.8, absent if p <= 0.2; between: empty set
    p = np.array([[0.5], [0.5], [0.9], [0.1]])
    y = np.array([[True], [False], [True], [False]])
    assert cf.predict(p, cal)[:, 0].tolist() == [cf.UNSURE, cf.UNSURE, cf.PRESENT, cf.ABSENT]  # exact tie at 0.5
    r = cf.report(p, y, cal)[0]
    assert r["empty_sets"] == 2 and r["coverage_pos"] == 0.5 and r["coverage_neg"] == 0.5
    assert cf.predict(np.array([[0.6], [0.4]]), cal)[:, 0].tolist() == [cf.PRESENT, cf.ABSENT]  # nearer label


def test_confident_errors_stay_within_alpha():
    """The guarantee the product states: wrong "absent" <= alpha of true positives, wrong "present" <= alpha of
    true negatives (in expectation), with empty sets filled."""
    rng = np.random.default_rng(3)
    wrong_abs, wrong_pres = [], []
    for _ in range(300):
        pv, yv = _draw(rng, 400)
        pt, yt = _draw(rng, 400)
        c = cf.predict(pt, cf.fit(pv, yv, 0.1))[:, 0]
        wrong_abs.append((c[yt[:, 0]] == cf.ABSENT).mean())
        wrong_pres.append((c[~yt[:, 0]] == cf.PRESENT).mean())
    assert np.mean(wrong_abs) <= 0.1 + 0.01 and np.mean(wrong_pres) <= 0.1 + 0.01


def test_separate_alpha_for_wrong_likely_calls():
    rng = np.random.default_rng(5)
    p, y = _draw(rng, 3000, prev=0.05)  # a rare statement: almost every record is a true negative
    one = cf.fit(p[:1500], y[:1500], 0.1)
    two = cf.fit(p[:1500], y[:1500], 0.1, alpha_neg=0.005)
    assert two["q_pos"] == one["q_pos"] and two["q_neg"][0] > one["q_neg"][0]  # only the "likely" side tightens
    r1, r2 = cf.record_report(p[1500:], y[1500:], one), cf.record_report(p[1500:], y[1500:], two)
    assert r2["wrong_likely_per_record"] < r1["wrong_likely_per_record"] / 5
    assert r2["wrong_likely_per_record"] <= 0.005 + 0.01  # the bound holds, up to sampling noise
    with pytest.raises(ValueError):
        cf.fit(p, y, 0.1, alpha_neg=0)


def test_unlikely_is_never_said_above_one_half():
    """A common finding (90% of records) whose model is good but not perfect: alpha puts its "absent" cut-off high."""
    rng = np.random.default_rng(3)
    y = rng.random(6000) < 0.9
    p = 1 / (1 + np.exp(-np.where(y, rng.normal(3, 1.2, 6000), rng.normal(0.5, 1.2, 6000))))[:, None]
    cal = cf.fit(p[:3000], y[:3000, None], 0.1)
    raw = cf.predict(p[3000:], cal)
    said = cf.spoken(p[3000:], raw)
    t, q = y[3000:, None], p[3000:]
    assert ((raw == cf.ABSENT) & (q > 0.5)).any() and not ((said == cf.ABSENT) & (q > 0.5)).any()
    changed = said != raw
    assert (said[changed] == cf.UNSURE).all() and (raw[changed] == cf.ABSENT).all()  # nothing else moves
    assert ((said == cf.ABSENT) & t).sum() <= ((raw == cf.ABSENT) & t).sum()
    refused = np.full((1, 3), -2, np.int8)  # no call stays no call, whatever the missing probability
    assert (cf.spoken(np.full((1, 3), np.nan), refused) == -2).all()
