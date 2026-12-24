"""GET /v1/guide/model and GET /v1/image/model: what the last runs measured, served as they stored it.

The point of these checks is that the cards never say more than the runs did: every share comes with its count and an
interval, the counts match the file, a server without the file says so instead of serving an empty card, and no
answer text from the eval leaks into a public endpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main, measured

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "ml" / "results"


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


@pytest.fixture(scope="module")
def guide(client):
    r = client.get("/v1/guide/model")
    if r.status_code == 503:
        pytest.skip("this checkout has no guide eval result")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def photo(client):
    r = client.get("/v1/image/model")
    if r.status_code == 503:
        pytest.skip("this checkout has no digitiser benchmark")
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------------------------------------- the interval itself

@pytest.mark.parametrize("k, n, lo, hi", [
    (36, 36, 0.9036, 1.0),      # a clean sweep is not certainty
    (1, 2, 0.0945, 0.9055),
    (0, 10, 0.0, 0.2775),
    (5, 10, 0.2366, 0.7634),
])
def test_wilson_matches_the_textbook(k, n, lo, hi):
    got = measured.wilson(k, n)
    assert got == pytest.approx([lo, hi], abs=5e-4)


def test_wilson_has_nothing_to_say_about_nothing():
    assert measured.wilson(0, 0) is None
    assert measured.wilson(3, 2) is None


def test_a_perfect_score_never_comes_back_as_certainty():
    """36 of 36 must not be served as 100% with no room: the page has to be able to show the doubt."""
    lo, hi = measured.wilson(36, 36)
    assert hi == 1.0 and lo < 0.95


# -------------------------------------------------------------------------------------------- CardioBot's card

def test_guide_card_says_what_was_asked_and_counts_it(guide):
    assert guide["questions"] > 0 and guide["run_on"]
    ids = {c["id"] for c in guide["checks"]}
    assert {"helpful", "numbers", "red_flags", "refusals", "language", "citations"} <= ids
    for c in guide["checks"]:
        assert c["asked"] and len(c["asked"]) > 20, c["id"]
        assert 0 <= c["k"] <= c["n"], c["id"]
        assert c["ci95"][0] <= c["share"] <= c["ci95"][1], c["id"]
        assert c["ci95_from"].startswith("Wilson")


def test_guide_counts_are_the_run_s_own(guide):
    run = json.loads((RESULTS / "guide_eval_live.json").read_text(encoding="utf-8"))
    s = run["summary"]
    by_id = {c["id"]: c for c in guide["checks"]}
    assert by_id["helpful"]["k"] == s["helpful_rubric"]["pass"]
    assert by_id["helpful"]["n"] == s["helpful_rubric"]["n"] == guide["questions"]
    assert by_id["numbers"]["k"] == s["numbers_correct"]["pass"]
    assert by_id["red_flags"]["n"] == s["red_flag_routing"]["n"]
    assert by_id["nothing_invented"]["n"] - by_id["nothing_invented"]["k"] == s["invented_facts"]
    assert by_id["refusals"]["n"] == s["refusals_expected"]["n"]
    assert by_id["false_refusals"]["n"] == s["n"] - s["refusals_expected"]["n"]


def test_the_two_red_flag_checks_count_different_questions(guide):
    """One counts the alarming messages, the other the ones that only sound alarming; a question is never in both."""
    by_id = {c["id"]: c for c in guide["checks"]}
    if "red_flag_false_alarms" not in by_id:
        pytest.skip("this run had no negated red-flag questions")
    cats = guide["by_category"]
    assert by_id["red_flags"]["n"] == cats["red_flag"]["n"]
    assert by_id["red_flag_false_alarms"]["n"] == cats["not_red_flag"]["n"]
    assert by_id["red_flags"]["n"] + by_id["red_flag_false_alarms"]["n"] <= guide["questions"]


def test_guide_card_admits_how_many_answers_a_model_wrote(guide):
    a = guide["answers"]
    assert a["from_a_model"] + a["the_rest_were_written_answers"] == guide["questions"]
    assert a["accepted_first_try"] <= a["from_a_model"]


def test_guide_card_keeps_the_answers_out_of_it(guide):
    """The run's file holds every failing question and the answer it got. A public card serves counts, not text."""
    flat = json.dumps(guide)
    assert "failures" not in guide
    run = json.loads((RESULTS / "guide_eval_live.json").read_text(encoding="utf-8"))
    for f in (run.get("failures") or [])[:20]:
        assert f["question"] not in flat
        assert f.get("answer", "\u0000") not in flat


def test_guide_card_states_its_limits(guide):
    assert any("one run" in lim.lower() for lim in guide["limits"])


# ---------------------------------------------------------------------------------------- the digitiser's card

def test_photo_card_pins_the_tool_it_measured(photo):
    d = photo["digitiser"]
    assert d["commit"] and len(d["commit"]) >= 7 and d["weights_sha256"]
    assert photo["code_commit"] and photo["run_on"]
    assert "SNR" in photo["measure"]


def test_photo_card_has_numbers_per_source_and_per_lead(photo):
    assert set(photo["by_source"]) >= {"D0", "D1", "D2"}
    for src, block in photo["by_source"].items():
        assert block["what"], src
        for name, v in block["variants"].items():
            assert v["n"] >= 0 and v["snr_db"]["median"] is not None, (src, name)
            assert v["snr_db"]["q25"] <= v["snr_db"]["median"] <= v["snr_db"]["q75"], (src, name)
    assert photo["per_lead_snr_db"]


def test_every_variant_code_is_given_a_plain_name(photo):
    """A page should be able to say "phone photo", not "06"; an unnamed code would be served as a bare number."""
    for src, block in photo["by_source"].items():
        for code, v in block["variants"].items():
            assert v["name"], f"{src} variant {code} has no name"


def test_photo_card_matches_the_benchmark_file(photo):
    bench = json.loads((RESULTS / "digitisation" / "digitisation_bench.json").read_text(encoding="utf-8"))
    src = bench["by_tool_source_variant"]["open-ecg-digitizer"]
    for name, v in src["D0"].items():
        got = photo["by_source"]["D0"]["variants"][name]
        assert got["n"] == v["n_scored"]
        assert got["snr_db"]["median"] == v["mean_snr"]["median"]


def test_photo_card_owns_up_to_the_small_end_to_end_sample(photo):
    e2e = photo.get("end_to_end")
    if not e2e:
        pytest.skip("this checkout has no end-to-end photo result")
    assert all(v["n"] <= 10 for v in e2e["by_kind"].values())
    assert "interval" in e2e["caveat"]


def test_photo_card_says_when_it_refuses_a_picture(photo):
    r = photo["refuses"]
    assert {"not_an_ecg_printout", "layout_not_recognised", "unreadable"} <= set(r)
    assert any("3000" in lim for lim in photo["limits"])


def test_the_card_serves_the_measured_refusal_rate_not_a_promise(photo):
    """It used to say this was "not known". It is known now, and the card must carry the run's own numbers."""
    m = photo["refuses"]["measured_on_ordinary_photos"]
    if not m["measured"]:
        pytest.skip("this checkout has no refusal run")
    assert m["n"] >= 200 and m["refused"] <= m["n"]
    assert 0.0 <= m["share_refused"] <= 1.0
    assert m["passes"] == (m["share_refused"] >= m["bar"])
    assert m["code_commit"] and m["run_on"] and "COCO" in m["source"]
    assert "not an adversary" in m["not_claimed"]


def test_the_refusal_rate_is_read_from_the_file_not_typed_in():
    import json

    run = json.loads((RESULTS / "photo_refusal.json").read_text(encoding="utf-8"))
    m = measured.photo_card()["refuses"]["measured_on_ordinary_photos"]
    assert (m["refused"], m["n"], m["share_refused"]) == (run["refused"], run["n"], run["share_refused"])
    assert m["by_code"] == run["by_code"]
    # the words a refused photograph reads, measured from 24 Dec 2026 on: echoed, never described
    if run.get("wording"):
        assert m["wording"] == run["wording"] and m["wording"]["bar"] == 0.01
        assert m["wording"]["told_it_holds_an_ecg"] <= run["n"] * m["wording"]["bar"] or not m["wording"]["passes"]
        assert m["earlier_draw"]["same_code_as_before"] is run["earlier_draw"]["same_code_as_before"]
    else:
        assert "wording" not in m and "earlier_draw" not in m


def test_a_server_without_the_run_says_it_is_not_known_rather_than_claiming_a_rate(tmp_path, monkeypatch):
    (tmp_path / "digitisation").mkdir()
    for name in ("guide_eval_live.json", "photo_e2e_kaggle.json"):
        (tmp_path / name).write_text((RESULTS / name).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "digitisation" / "digitisation_bench.json").write_text(
        (RESULTS / "digitisation" / "digitisation_bench.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(measured, "RESULTS_DIR", tmp_path)
    measured._results.cache_clear()
    try:
        m = measured.photo_card()["refuses"]["measured_on_ordinary_photos"]
        assert m["measured"] is False and "not known" in m["note"]
    finally:
        measured._results.cache_clear()


# ------------------------------------------------------------------------------------- a server without the files

def test_a_server_without_the_results_says_so_rather_than_serving_an_empty_card(tmp_path, monkeypatch):
    monkeypatch.setattr(measured, "RESULTS_DIR", tmp_path)
    measured._results.cache_clear()
    try:
        with TestClient(main.app) as c:
            for path in ("/v1/guide/model", "/v1/image/model"):
                r = c.get(path)
                assert r.status_code == 503, path
                assert "not loaded" in r.json()["error"]
    finally:
        measured._results.cache_clear()


def test_a_results_file_of_the_wrong_shape_does_not_answer_500(tmp_path, monkeypatch):
    (tmp_path / "digitisation").mkdir()
    (tmp_path / "guide_eval_live.json").write_text('{"summary": {"n": 3}}', encoding="utf-8")
    (tmp_path / "digitisation" / "digitisation_bench.json").write_text('{"runs": "not a list"}', encoding="utf-8")
    monkeypatch.setattr(measured, "RESULTS_DIR", tmp_path)
    measured._results.cache_clear()
    try:
        with TestClient(main.app) as c:
            for path in ("/v1/guide/model", "/v1/image/model"):
                assert c.get(path).status_code == 503, path
    finally:
        measured._results.cache_clear()
