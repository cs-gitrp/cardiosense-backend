"""GET /v1/external/model: a hospital's score beside this model's own score ON THE SAME FINDINGS.

The reason this endpoint exists is a presentation error that reversed a conclusion. Each hospital labels 6 to 17
of the 71 findings this model reports, and those are not a random few; setting a hospital's macro against the
all-71 home macro of 0.938 therefore flatters or damns it by which findings it happens to carry. On SPH Shandong
it turned a drop into an apparent gain. These tests hold the honest comparison in place.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main, measured

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def card():
    with TestClient(main.app) as c:
        r = c.get("/v1/external/model")
    if r.status_code == 503:
        pytest.skip("this checkout has no external validation results")
    assert r.status_code == 200, r.text
    return r.json()


def test_every_hospital_is_compared_with_home_on_its_own_findings(card):
    assert card["datasets"], "no external dataset served"
    for name, d in card["datasets"].items():
        lfl = d["like_for_like"]
        assert lfl["comparable"] is True, name
        assert lfl["findings"] >= 1, name
        # the comparison is a pair of macros over the SAME findings, and the difference is their difference
        # exactly, not approximately: the card's own numbers must add up for a reader who checks by hand
        assert lfl["difference"] == round(lfl["macro_auc_there"] - lfl["macro_auc_at_home_same_findings"], 4), name
        for code, row in lfl["per_finding"].items():
            assert row["difference"] == round(row["there"] - row["at_home"], 4), (name, code)
        assert len(lfl["per_finding"]) == lfl["findings"], name


def test_the_home_figure_comes_from_the_bundle_that_produced_the_run(card):
    """Not from whatever model this server happens to serve. The test suite serves a small pilot bundle, so if the
    card read the served model it would be setting a hospital's scores against a different model's home scores -
    a mismatch invisible in the output. Each run names its bundle and that is the one used."""
    for b in card["home"]["bundles"]:
        home = {s["code"]: s["test"]["auc"]
                for s in json.loads((measured.REGISTRY_DIR / b / "bundle.json").read_text(encoding="utf-8"))
                ["statements"]}
        assert card["home"]["findings"][b] == len(home)
        assert card["home"]["macro_auc_all_findings"][b] == pytest.approx(sum(home.values()) / len(home), abs=5e-5)
    served = {s["file"]: s["home_scores_from"] for s in card["sources"]}
    assert all(v in card["home"]["bundles"] for v in served.values() if v)
    for name, d in card["datasets"].items():
        bundle = d["like_for_like"].get("bundle") or card["home"]["bundles"][0]
        home = {s["code"]: s["test"]["auc"]
                for s in json.loads((measured.REGISTRY_DIR / bundle / "bundle.json").read_text(encoding="utf-8"))
                ["statements"]}
        for code, row in d["like_for_like"]["per_finding"].items():
            assert row["at_home"] == pytest.approx(home[code], abs=5e-5), (name, code)


def test_a_missing_bundle_is_said_not_silently_swapped():
    """The failure that matters: if the bundle a run used is not on this server, the card must refuse to compare
    rather than reach for another model's numbers."""
    out = measured._like_for_like({"AFIB": {"auc_answered": 0.7}}, {}, "a-bundle-that-is-not-here")
    assert out["comparable"] is False and "a-bundle-that-is-not-here" in out["why"]
    assert measured._home_statement_aucs("no-such-bundle-v9") == {}


def test_the_hospital_figures_come_from_the_results_files(card):
    runs = {}
    for f in measured.EXTERNAL_FILES:
        p = measured.RESULTS_DIR / f
        if p.exists():
            runs |= json.loads(p.read_text(encoding="utf-8"))["datasets"]
    for name, d in card["datasets"].items():
        assert d["macro_auc_answered"] == runs[name]["macro_auc_answered"], name
        for code, row in d["like_for_like"]["per_finding"].items():
            assert row["there"] == pytest.approx(runs[name]["statements"][code]["auc_answered"], abs=5e-5)


def test_shandong_is_a_drop_not_a_gain(card):
    """The case that proves the point. Against the all-71 macro this hospital looks better than home; against home
    on its own twelve findings it is worse. If this ever flips back, the unfair comparison has returned."""
    d = card["datasets"].get("sph_shandong_china")
    if d is None:
        pytest.skip("SPH Shandong not in this checkout")
    lfl = d["like_for_like"]
    all_findings = card["home"]["macro_auc_all_findings"]["ptbxl71-combined-v1"]
    assert lfl["macro_auc_there"] > all_findings            # the flattering comparison: looks like a gain
    assert lfl["macro_auc_there"] < lfl["macro_auc_at_home_same_findings"]   # the honest one: it is a drop
    assert lfl["difference"] < 0


def test_every_hospital_scores_below_home_on_its_own_findings(card):
    """As measured on 25 Dec 2026, all five do. This is the finding, so it is pinned: if a future run reverses it
    for any hospital that is a real change and should fail here until someone has looked at it."""
    for name, d in card["datasets"].items():
        assert d["like_for_like"]["difference"] < 0, name


def test_the_card_says_what_it_does_not_control_for(card):
    """Same findings is not same patients. A card that omitted this would invite reading the gap as a clean
    measure of either hospital."""
    assert "not for which patients" in card["not_claimed"]
    assert "interval" in card["interval_note"].lower()
    assert card["home"]["why_not_to_compare_with_it"]
    for s in card["sources"]:
        assert s["file"].startswith("ml/results/") and s["code_commit"]


def test_a_finding_this_model_does_not_report_is_named_not_dropped_silently():
    home = {"AFIB": 0.9, "SR": 0.8}
    stats = {"AFIB": {"auc_answered": 0.7, "n_pos": 10}, "MADEUP": {"auc_answered": 0.99, "n_pos": 5}}
    lfl = measured._like_for_like(stats, home)
    assert lfl["findings"] == 1 and lfl["findings_not_in_this_model"] == ["MADEUP"]
    assert lfl["macro_auc_there"] == 0.7 and lfl["macro_auc_at_home_same_findings"] == 0.9
    assert measured._like_for_like({"NOPE": {"auc_answered": 1.0}}, home)["comparable"] is False


# ------------------------------------------------------------------ the interval, when the resampling run is here

def test_every_drop_interval_excludes_zero(card):
    """The point of an interval here. Each hospital scores below home on its own findings; if an interval ever
    crossed zero that hospital's drop would be noise and the card must not read as if it were a result."""
    for name, d in card["datasets"].items():
        ci = d["like_for_like"].get("ci95")
        if ci is None:
            pytest.skip("the resampling run is not on this server")
        lo, hi = ci["difference"]
        assert lo <= d["like_for_like"]["difference"] <= hi, name
        assert hi < 0, f"{name}: the drop's interval includes zero"


def test_the_interval_is_not_built_from_the_per_finding_ones(card):
    """Findings on one patient move together, so pooling their intervals would understate the spread. The card has
    to say which it did, because the two are indistinguishable from the numbers alone."""
    if card.get("interval_source") is None:
        pytest.skip("the resampling run is not on this server")
    assert "whole ECGs" in card["interval_note"]
    assert card["interval_source"]["file"].endswith("external_macro.json")
    assert "bundle" in card["interval_source"]["home_point_estimates_from"]


def test_the_interval_run_repeated_the_published_one(card):
    """These intervals come from a later run of the same code. If it had not reproduced the published AUCs the
    intervals would belong to different numbers than the ones beside them."""
    for name, d in card["datasets"].items():
        if "ci95" not in d["like_for_like"]:
            pytest.skip("the resampling run is not on this server")
        assert d["like_for_like"]["repeats_the_published_run"] is True, name


def test_the_interval_is_wide_enough_to_be_real(card):
    """A sanity bound: an interval narrower than a thousandth on 3000 records would mean the resampling did not
    resample. Catches a seed or an indexing mistake that silently returns the point estimate."""
    for name, d in card["datasets"].items():
        ci = d["like_for_like"].get("ci95")
        if ci is None:
            pytest.skip("the resampling run is not on this server")
        for what in ("there", "at_home_same_findings", "difference"):
            lo, hi = ci[what]
            assert hi - lo > 0.001, (name, what)


# --------------------------------------------------------- no measurement may be typed into a card's own prose

def test_no_served_card_types_a_measurement_into_its_prose():
    """Every number on the site is read from the file that produced it; a figure typed into a sentence cannot be.
    It is right the day it is written and silently wrong after the next run, and nothing fails when it rots.

    Both of this card's own lapses were of exactly that kind (25 Dec 2026): a bundle-versus-readings agreement
    the server cannot compute, and a drop restated in prose while sitting in the data beside it.
    """
    import re

    bad = []

    def walk(o, where):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{where}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{where}[{i}]")
        elif isinstance(o, str):
            for m in re.finditer(r"(?<![\w.])0\.\d{2,}", o):   # 0.95, 0.0004: a measurement, not a count
                bad.append(f"{where}: {m.group(0)} in {o[max(0, m.start() - 40):m.start() + 20]!r}")

    for name, build in (("image_card", measured.photo_card), ("guide_card", measured.guide_card),
                        ("external_card", measured.external_card)):
        try:
            walk(build(), name)
        except Exception:        # a card this checkout cannot build is not this test's business
            continue
    assert not bad, "a measurement is typed into a card's prose:\n  " + "\n  ".join(bad)
