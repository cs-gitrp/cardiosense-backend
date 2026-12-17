import numpy as np
import pytest

from cardiosense_ml.vision import tta_analysis as ta


def test_aurc_perfect_and_worst_order():
    err = np.array([0, 0, 1, 1], float)
    good = ta.aurc(np.array([0, 1, 2, 3]), err)  # errors answered last
    bad = ta.aurc(np.array([3, 2, 1, 0]), err)   # errors answered first
    # good: risks at coverage 1..4 = 0, 0, 1/3, 1/2 ; bad: 1, 1, 2/3, 1/2
    assert good == pytest.approx(np.mean([0, 0, 1 / 3, 1 / 2]))
    assert bad == pytest.approx(np.mean([1, 1, 2 / 3, 1 / 2]))


def test_aurc_all_tied_is_the_random_expectation():
    err = np.array([1, 0, 0, 1], float)
    rng = np.random.default_rng(0)
    sims = [ta.aurc(rng.random(4), err[rng.permutation(4)]) for _ in range(20000)]
    assert ta.aurc(np.zeros(4), err) == pytest.approx(np.mean(sims), abs=0.01)
    assert ta.aurc(np.zeros(4), err) == pytest.approx(0.5)


def test_aurc_partial_ties():
    err = np.array([0, 1, 0, 1, 1], float)
    d = np.array([0, 1, 1, 2, 2])
    rng = np.random.default_rng(1)
    sims = []
    for _ in range(20000):
        order = np.lexsort((rng.random(5), d))
        cum = np.cumsum(err[order])
        sims.append(np.mean(cum / np.arange(1, 6)))
    assert ta.aurc(d, err) == pytest.approx(np.mean(sims), abs=0.005)


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(2)
    z_true = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-z_true))).astype(float)
    assert ta.fit_temperature(z_true * 3, y) == pytest.approx(3, rel=0.08)


def _item(rec, y, call, doubt):
    S = len(y)
    return {"record": rec, "y": np.array(y), "call": np.array(call), "mask": np.ones(S, bool),
            "doubt": {"a": np.array(doubt, float), "b": np.zeros(S)}}


def test_macro_and_bootstrap_prefer_the_informative_arm():
    rng = np.random.default_rng(3)
    items = []
    for r in range(60):
        y = rng.integers(0, 2, 3)
        wrong = rng.random(3) < 0.3
        call = np.where(wrong, 1 - y, y)
        doubt = wrong + rng.normal(0, 0.3, 3)  # arm a sees the errors
        items.append(_item(f"R{r}", y, call, doubt))
    res = ta.paired_bootstrap(items, "a", "b", n_boot=300)
    assert res["diff"] < 0 and res["ci"][1] < 0
    assert res["n_records"] == 60


def test_statements_without_positives_or_cutoffs_are_skipped():
    it = _item("R1", [0, 1], [0, 0], [0, 1])
    it["mask"] = np.array([True, False])
    assert np.isnan(ta.macro_aurc([it], "a"))


def test_arm5_ranks_inf_as_most_doubtful():
    items = [{"doubt": {"arm1": np.array([0.0]), "arm4": np.array([v])}} for v in (0.1, np.inf, 0.2)]
    ta.add_arm5(items)
    assert max(range(3), key=lambda i: items[i]["doubt"]["arm5"][0]) == 1
