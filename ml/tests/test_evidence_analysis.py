"""Evidence analyses on synthetic data: labels, statistics, subgroups and the failure gallery."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from cardiosense_ml.evidence import failures as F
from cardiosense_ml.evidence import labels as L
from cardiosense_ml.evidence import stats
from cardiosense_ml.evidence import subgroups as S


# ------------------------------------------------------------------------------------------------ labels
def _meta():
    meta = pd.DataFrame({
        "ecg_id": [1, 2, 3, 4, 5],
        "age": [30, 45, 70, 300, np.nan], "sex": [0, 1, 1, 0, np.nan],
        "scp_codes": [{"NORM": 100.0, "SR": 0.0}, {"IMI": 50.0, "ILMI": 100.0}, {"LVH": 100.0, "IMI": 100.0},
                      {"AFIB": 0.0}, {"NORM": 80.0}],
        "strat_fold": [1, 2, 9, 10, 10], "validated_by_human": [True, False, True, True, True],
        "static_noise": [np.nan, " , I-V1, ", np.nan, np.nan, np.nan],
        "baseline_drift": [np.nan, np.nan, np.nan, "V2", np.nan]}).set_index("ecg_id")
    scp = pd.DataFrame({"diagnostic": [1, 1, 1, 1, np.nan, np.nan], "form": [np.nan] * 6,
                        "rhythm": [np.nan, np.nan, np.nan, np.nan, 1, 1],
                        "diagnostic_class": ["NORM", "MI", "MI", "HYP", np.nan, np.nan],
                        "diagnostic_subclass": ["NORM", "IMI", "IMI", "LVH", np.nan, np.nan]},
                       index=["NORM", "IMI", "ILMI", "LVH", "SR", "AFIB"])
    return meta, scp


def test_age_bands_and_sex():
    assert [L.age_band(a) for a in (0, 39.9, 40, 59, 60, 74, 75, 89, 300, np.nan)] == \
        ["<40", "<40", "40-59", "40-59", "60-74", "60-74", "75+", "75+", "75+", None]
    assert [L.sex_name(s) for s in (0, 1, np.nan, None)] == ["male", "female", None, None]


def test_record_table_labels_dominant_and_noise():
    meta, scp = _meta()
    codes = ["AFIB", "ILMI", "IMI", "LVH", "NORM", "SR"]
    t = L.record_table(meta, scp, codes)
    assert t["y"].tolist()[1] == [0, 1, 1, 0, 0, 0]
    assert np.isnan(t["likelihood"][0, 0]) and t["likelihood"][1, 2] == 50.0
    # record 2: ILMI (100) beats IMI (50); record 3: IMI and LVH tie at 100 -> the rarer in folds 1-8 (LVH: 0 there)
    assert codes[t["dominant"][1]] == "ILMI" and codes[t["dominant"][2]] == "LVH"
    assert t["superclass"].tolist() == [0, 1, 4, -1, 0]  # NORM, MI, HYP, none (AFIB only), NORM
    assert t["noted_noise"].tolist() == [False, True, False, True, False]
    assert t["validated_by_human"].tolist() == [True, False, True, True, True]
    assert t["train_positives"].tolist() == [0, 1, 1, 0, 1, 1]
    assert L.statement_group(scp, "IMI") == "MI" and L.statement_group(scp, "AFIB") == "rhythm"


# ------------------------------------------------------------------------------------------------ stats
def test_auc_matches_sklearn_with_ties_and_undefined():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (300, 4))
    p = np.round(rng.random((300, 4)) + y * 0.3, 1)  # ties
    y[:, 3] = 0
    a = stats.auc_columns(y, p)
    for j in range(3):
        assert a[j] == pytest.approx(roc_auc_score(y[:, j], p[:, j]))
        assert stats.auc(y[:, j], p[:, j]) == pytest.approx(a[j])
    assert np.isnan(a[3]) and stats.auc(y[:, 3], p[:, 3]) is None


def test_at_cutoff_counts_and_rates():
    r = stats.at_cutoff(np.array([1, 1, 1, 0, 0, 0, 0]), np.array([1, 1, 0, 1, 0, 0, 0]))
    assert (r["tp"], r["fn"], r["fp"], r["tn"], r["n"], r["positives"]) == (2, 1, 1, 3, 7, 3)
    assert r["sensitivity"] == pytest.approx(2 / 3, abs=1e-4) and r["specificity"] == 0.75 and r["ppv"] == pytest.approx(2 / 3, abs=1e-4)
    empty = stats.at_cutoff(np.array([0, 0]), np.array([0, 0]))
    assert empty["sensitivity"] is None and empty["ppv"] is None and empty["specificity"] == 1.0


def test_reliability_bins_cover_every_pair():
    p = np.array([0.05, 0.15, 0.95, 0.99, 1.0])
    bins = stats.reliability(np.array([0, 0, 1, 1, 1]), p)
    assert sum(b["n"] for b in bins) == 5 and bins[-1]["n"] == 3 and bins[-1]["observed"] == 1.0
    assert bins[5]["n"] == 0 and bins[5]["mean_predicted"] is None


# ------------------------------------------------------------------------------------------------ subgroups
def _synthetic(n=800, k=4, seed=1):
    rng = np.random.default_rng(seed)
    sex = rng.choice(np.array(["female", "male", None], object), n, p=[0.48, 0.48, 0.04])
    band = rng.choice(np.array(["<40", "40-59", "60-74", "75+"], object), n)
    y = (rng.random((n, k)) < [0.3, 0.2, 0.1, 0.006]).astype(np.int8)
    noise = np.where(sex == "female", 0.8, 0.3)[:, None]  # the model is worse for women
    p = 1 / (1 + np.exp(-(3 * (y - 0.5) + rng.normal(0, 1, (n, k)) * noise * 3)))
    thr = np.tile([0.5, 0.5, np.nan, 0.5], (n, 1))
    rec = {"sex": sex, "age_band": band, "train_positives": np.array([500, 300, 100, 5])}
    return y, p, thr, rec


def test_subgroups_numbers_carry_their_n_and_flag_small_groups():
    y, p, thr, rec = _synthetic()
    body = S.analyse(y, p, thr, rec, list("ABCD"), {"A": "Alpha"}, np.ones(len(y), bool), n_boot=100)
    a = body["statements"][0]
    assert a["name"] == "Alpha" and set(a["groups"]) == {"all", "sex:female", "sex:male", "age:<40", "age:40-59",
                                                         "age:60-74", "age:75+"}
    for st in body["statements"]:
        for g, cell in st["groups"].items():
            assert {"n", "positives", "auc", "auc_ci95", "too_few"} <= set(cell)
            assert cell["n"] == body["groups"][g]["n"]
            if cell["auc"] is not None:
                assert cell["auc_ci95"][0] <= cell["auc"] <= cell["auc_ci95"][1]
            if cell["at_cutoff"] is not None:
                assert cell["at_cutoff"]["n"] == cell["n"]
    d = body["statements"][3]["groups"]["all"]
    assert d["too_few"] and d["positives"] < 10
    assert body["statements"][2]["groups"]["all"]["at_cutoff"] is None  # no cut-off for this statement
    m = body["macro"]
    assert m["all"]["statements"] == 3 and m["all"]["n"] == 800 and m["all"]["answered"] == 800
    assert m["sex:female"]["macro_auc"] < m["sex:male"]["macro_auc"]
    diff = body["common"]["sex"]["female_minus_male"]
    assert diff["difference"] < 0 and diff["ci95"][1] < 0 and diff["n_female"] + diff["n_male"] < 800
    assert "D" not in body["common"]["sex"]["statements"]


def test_subgroup_auc_equals_a_direct_computation():
    y, p, thr, rec = _synthetic(seed=2)
    body = S.analyse(y, p, thr, rec, list("ABCD"), {}, np.ones(len(y), bool), n_boot=10)
    f = rec["sex"] == "female"
    assert body["statements"][0]["groups"]["sex:female"]["auc"] == pytest.approx(roc_auc_score(y[f, 0], p[f, 0]),
                                                                                abs=1e-4)
    at = body["statements"][0]["groups"]["sex:female"]["at_cutoff"]
    assert at["tp"] == int(((p[f, 0] >= 0.5) & (y[f, 0] == 1)).sum())


def test_subgroup_calibration_by_statement_group():
    y, p, thr, rec = _synthetic(seed=3)
    body = S.analyse(y, p, thr, rec, list("ABCD"), {}, np.ones(len(y), bool), n_boot=5,
                     statement_groups={"A": "MI", "B": "MI", "C": "form", "D": "rhythm"})
    assert set(body["calibration"]) == {"MI", "form", "rhythm"}
    assert body["calibration"]["MI"]["pairs"] == 2 * len(y)
    assert sum(b["n"] for b in body["calibration"]["MI"]["bins"]) == 2 * len(y)


def test_record_thresholds_follow_the_bundle_that_read(tmp_path):
    for name, t in (("a", [0.1, None]), ("b", [0.7, 0.2])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "bundle.json").write_text(json.dumps({"name": name, "task": "all", "statements": [
            {"code": "X", "threshold": t[0]}, {"code": "Y", "threshold": t[1]}]}))
    thr = S.bundle_thresholds(tmp_path / "a")
    got = S.record_thresholds([{"bundle": "b"}, {"bundle": "a"}], thr)
    assert got[0].tolist() == [0.7, 0.2] and got[1][0] == 0.1 and np.isnan(got[1][1])


# ------------------------------------------------------------------------------------------------ failures
def test_reasons_follow_the_preregistered_order():
    base = dict(positive=True, verdict="good", noted_noise=False, likelihood=100.0, validated=True, related=False,
                p=0.01, cutoff=0.5, train_positives=500)
    assert F.reasons_for(**base) == ["unexplained"]
    assert F.reasons_for(**{**base, "verdict": "usable"}) == ["poor_quality"]
    assert F.reasons_for(**{**base, "noted_noise": True, "likelihood": 50.0}) == ["poor_quality", "label_uncertain"]
    assert F.reasons_for(**{**base, "likelihood": 0.0}) == ["unexplained"]  # 0 = not graded
    assert F.reasons_for(**{**base, "positive": False, "likelihood": 50.0}) == ["unexplained"]
    assert F.reasons_for(**{**base, "validated": False}) == ["label_uncertain"]
    assert F.reasons_for(**{**base, "related": True}) == ["related_label"]
    assert F.reasons_for(**{**base, "p": 0.3}) == ["near_cutoff"]  # |logit 0.3 - logit 0.5| = 0.85
    assert F.reasons_for(**{**base, "p": 0.2}) == ["unexplained"]  # 1.39 > 1
    assert F.reasons_for(**{**base, "cutoff": None, "train_positives": 49}) == ["rare"]


def _cases(n):
    return [{"ecg_id": i + 1, "age": 50, "sex": "female", "labels": {}, "verdict": "good", "problems": {},
             "bundle": "b", "routed_mV": None, "status": "ok", "noted_noise": False, "validated_by_human": True}
            for i in range(n)]


def test_failure_lists_are_ruled_and_ordered():
    y = np.array([[1], [1], [1], [1], [0], [0], [0], [1]])
    p = np.array([[0.01], [0.02], [0.4], [0.9], [0.95], [0.6], [0.1], [0.001]])
    calls = np.array([[0], [0], [-1], [1], [1], [1], [0], [0]])
    cases = _cases(8)
    cases[7]["status"] = "refused"
    e = F.analyse(["X"], {"X": "Ex"}, y, p, calls, np.full((8, 1), 0.5), cases, np.full((8, 1), 100.0),
                  np.array([500]), {}, show=1)[0]
    assert e["counts"] == {"missed": 2, "false_alarms": 2, "cant_tell_positives": 1}
    assert [c["ecg_id"] for c in e["cases"]["missed"]] == [1]  # most confident miss first; refused never counted
    assert e["cases"]["false_alarms"][0]["ecg_id"] == 5 and e["cases"]["false_alarms"][0]["call"] == "likely"
    assert e["refused"] == 1 and e["positives"] == 5 and e["positives_answered"] == 4
    assert e["rates"]["missed_per_positive"] == 0.5
    assert sum(e["reason_counts"]["missed"].values()) == e["counts"]["missed"]
    c = e["cases"]["missed"][0]
    assert {"ecg_id", "age", "sex", "labels", "p", "cutoff", "call", "quality", "reason", "reasons"} <= set(c)


def test_failures_say_when_a_statement_has_no_positives_or_calls():
    y = np.zeros((4, 1), np.int8)
    e = F.analyse(["X"], {}, y, np.full((4, 1), 0.1), np.full((4, 1), -2), np.full((4, 1), np.nan), _cases(4),
                  np.full((4, 1), np.nan), np.array([3]), {})[0]
    assert e["no_test_positives"] and not e["has_calls"] and e["counts"]["missed"] == 0
    assert e["rates"]["missed_per_positive"] is None


def test_related_label_uses_the_diagnostic_subclass():
    _, scp = _meta()
    sib = F.subclass_siblings(scp, ["IMI", "ILMI", "LVH", "SR"])
    assert sib["IMI"] == {"ILMI"} and sib["LVH"] == set() and "SR" not in sib


def test_served_flags_win_and_only_float32_ties_may_differ():
    p = np.array([[0.2, 0.9], [0.5, 0.1]], np.float32)
    thr = np.array([[0.20000001, 0.5], [0.5, np.nan]])
    served = np.array([[1, 1], [-1, -1]], np.int8)  # row 2 refused: recomputed from the cut-offs
    assert S.served_flags(p, thr, served).tolist() == [[True, True], [True, False]]
    with pytest.raises(RuntimeError):
        S.served_flags(p, thr, np.array([[1, 0], [-1, -1]], np.int8))
