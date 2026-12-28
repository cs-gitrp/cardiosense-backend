"""The scoring behind the OCR bar, checked on text where the right answer is obvious.

A measurement is worth what its scorer is worth. These pin what "read correctly" means, so that a later change to
make a number look better has to break a test first.
"""
from __future__ import annotations

import pytest

from cardiosense_ml.vision import ocr_check as oc

WANT = ["Normal elektrisk akse", "Uspesifikk intraventrikulær forsinkelse", "Unormal EKG"]


def test_case_and_whitespace_are_forgiven_and_nothing_else():
    assert oc.norm("  Normal   elektrisk\tAKSE ") == "normal elektrisk akse"
    got = ["normal   ELEKTRISK akse", "Uspesifikk intraventrikulær forsinkelse", "Unormal EKG"]
    s = oc.score_page(got, WANT)
    assert s["read"] == 3 and s["share"] == 1.0 and s["missed_entirely"] == 0
    # a missing comma is not forgiven: the bar is exact
    assert oc.score_page(["Normal, elektrisk akse"], ["Normal elektrisk akse"])["read"] == 0


def test_running_words_together_is_a_failure_but_says_so():
    """The fault PP-OCRv4 actually makes. It must cost the bar - the statement dictionary matches on words - while
    the diagnostics show the characters were right, which is what points at the fix."""
    s = oc.score_page(["Normalelektriskakse", "Uspesifikkintraventrikulærforsinkelse", "Unormal EKG"], WANT)
    assert s["read"] == 1 and s["share"] == pytest.approx(1 / 3, abs=0.01)
    assert s["read_ignoring_spaces"] == 3 and s["read_ignoring_letters"] == 3
    assert s["missed_entirely"] == 0                       # misread, not missing
    joined = next(r for r in s["rows"] if r["want"] == "Normal elektrisk akse")
    assert joined["cer"] > 0 and joined["closest"] == "normalelektriskakse"


def test_a_nordic_letter_lost_is_separated_from_a_word_lost():
    s = oc.score_page(["Normal elektrisk akse", "Uspesifikk intraventrikulaer forsinkelse", "Unormal EKG"], WANT)
    assert s["read"] == 2 and s["read_ignoring_spaces"] == 2  # still wrong: ae is not æ
    assert s["read_ignoring_letters"] == 3                    # folding ae/o/a explains it entirely
    assert [r["has_nordic"] for r in s["rows"]] == [False, True, False]


def test_a_line_not_on_the_page_is_missed_not_misread():
    s = oc.score_page(["something else entirely"], ["Unormal EKG"])
    assert s["read"] == 0 and s["missed_entirely"] == 1 and s["rows"][0]["cer"] > oc.MISSED_ENTIRELY
    assert oc.score_page([], ["Unormal EKG"])["missed_entirely"] == 1


def test_what_is_offered_that_is_not_on_the_page_is_counted_too():
    """A person shown "SCHILLERSWITZERLAND Art.No.2.157050" as a machine statement is being told something about
    their heart that the page never said. Recall alone would score that page perfect."""
    got = ["Unormal EKG", "SCHILLERSWITZERLAND Art.No.2.157050", "Side1av2"]
    s = oc.score_page(got, ["Unormal EKG"], count_offered=True)
    assert s["read"] == 1 and s["share"] == 1.0
    assert s["offered"] == 3 and s["offered_not_a_statement"] == 2
    assert "Side1av2" in s["junk_shown"]
    assert "offered" not in oc.score_page(got, ["Unormal EKG"])


def test_pages_are_pooled_by_line_never_by_averaging_pages():
    """One page of 1 line and one of 99 must not count the same. 1 of 1 and 49 of 99 is 50 of 100, not 75%."""
    a = oc.score_page(["Unormal EKG"], ["Unormal EKG"])
    b = oc.score_page(["Unormal EKG"] * 49, ["Unormal EKG"] * 49 + ["missing line"] * 50)
    p = oc.pooled([a, b], bar=0.95)
    assert (p["lines"], p["read"]) == (100, 50) and p["share"] == 0.5 and p["passes"] is False
    assert p["failures"] == 50 and p["missed_entirely"] == 50
    assert oc.pooled([a], bar=0.95)["passes"] is True


def test_cer_is_a_rate_not_a_count():
    assert oc.cer("abcd", "abcd") == 0.0
    assert oc.cer("abcd", "abce") == pytest.approx(0.25)
    assert oc.cer("abcd", "") == pytest.approx(1.0)
    assert oc.cer("", "") == 0.0 and oc.cer("", "x") == 1.0


def test_a_misread_statement_is_still_a_statement_not_junk():
    """The filtering measure asks "is this the machine's words", not "is this spelt right". A statement the engine
    joined up or transliterated is the machine's words imperfectly read; the printer's catalogue number is not."""
    want = ["Høyre grenblokk", "Normal elektrisk akse", "Uspesifikk intraventrikulær forsinkelse"]
    offered = ["Hoyre grenblokk",                        # o-slash folded by the engine
               "Normalelektriskakse",                    # words run together
               "Uspesifikkintraventrikulaerforsinkelse",  # both at once
               "SCHILLERSWITZERLAND Art.No.2.157050",    # the printer talking about itself
               "Side1av2"]
    s = oc.score_page(offered, want, count_offered=True)
    assert s["offered"] == 5 and s["offered_is_a_statement"] == 3
    assert s["junk_shown"] == ["SCHILLERSWITZERLAND Art.No.2.157050", "Side1av2"]
    assert s["precision"] == 0.6
    # and the bar's own figure is unmoved by this: only one of the three is exactly right
    assert s["read"] == 0  # none exactly: Høyre/Hoyre, and the other two are joined
    p = oc.pooled([s], bar=0.95)
    assert p["precision"] == 0.6 and p["offered_not_a_statement"] == 2


def test_two_statements_run_into_one_line_are_not_junk():
    """The engine sometimes joins two statements. That is a reading fault and recall already charges for it;
    calling it junk as well would charge twice and make the filtering look worse than it is."""
    want = ["Sinusrytme", "Normal elektrisk akse"]
    s = oc.score_page(["Sinusrytme Normal elektrisk akse", "Side1av2"], want, count_offered=True)
    assert s["offered_is_a_statement"] == 1 and s["junk_shown"] == ["Side1av2"]
    assert s["read"] == 0            # neither was read as its own line: recall still charges for it


def _capture(lines, read, shown, offered, junk):
    return {"lines": lines, "read": read}, {"lines": lines, "read": shown, "offered": offered,
                                            "offered_not_a_statement": junk}


@pytest.mark.parametrize("read, shown, offered, junk, precision_ok, loss_ok", [
    (28, 27, 72, 10, False, True),      # set D's scanner pages: 86% of what is offered is a statement
    (28, 27, 100, 10, True, True),      # exactly 90% passes: the bar is "at least"
    (28, 27, 100, 11, False, True),
    (40, 36, 40, 0, True, False),       # nothing but statements, bought by dropping 4 of 66 that were read
])
def test_the_filter_must_offer_statements_and_not_buy_that_by_dropping_them(read, shown, offered, junk,
                                                                            precision_ok, loss_ok):
    served, kept = _capture(66, read, shown, offered, junk)
    v = oc.judge_filter({"00": served}, {"00": kept})
    assert v["bar"] == 0.90 and v["may_lose"] == 0.05       # not the 95% bar that judges the reading
    assert (v["by_capture"]["00"]["precision_passes"], v["by_capture"]["00"]["loss_passes"]) == (precision_ok, loss_ok)
    assert v["passes"] is (precision_ok and loss_ok)


def test_one_failing_capture_fails_the_filter_and_offering_nothing_is_not_a_pass():
    good, bad = _capture(66, 28, 27, 100, 5), _capture(66, 28, 27, 100, 20)
    assert not oc.judge_filter({"00": good[0], "01": bad[0]}, {"00": good[1], "01": bad[1]})["passes"]
    none = _capture(66, 0, 0, 0, 0)
    assert not oc.judge_filter({"00": none[0]}, {"00": none[1]})["passes"]


def test_correcting_a_record_changes_what_it_says_about_itself_and_no_figure(tmp_path):
    """Five results named the first answer key whichever key they used. Mending that must not touch a measurement."""
    import importlib.util
    import json
    from pathlib import Path

    ml = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("measure_ocr", ml / "tools" / "measure_ocr_statements.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    was = json.loads((ml / "results" / "ocr_statements_setd.json").read_text(encoding="utf-8"))
    for k in ("filtering", "amended"):
        was.pop(k, None)
    was["answer_key"]["file"] = "ml/cardiosense_ml/vision/d2_text_key.json"
    f = tmp_path / "r.json"
    f.write_text(json.dumps(was), encoding="utf-8")
    tool.amend(f, "2026-12-28", True)
    now = json.loads(f.read_text(encoding="utf-8"))
    assert now["answer_key"]["file"].endswith("d2_text_key_setd.json") and now["answer_key"]["why_this_key"]
    assert {k: v for k, v in now.items() if k not in ("answer_key", "filtering", "amended")} \
        == {k: v for k, v in was.items() if k != "answer_key"}
    assert now["filtering"]["bar"] == 0.90 and now["filtering"]["passes"] is False
    assert [c["loss_passes"] for c in now["filtering"]["by_capture"].values()] == [True, True, True]
    tool.amend(f, "2026-12-29", True)                       # nothing left to correct: the file is left alone
    assert json.loads(f.read_text(encoding="utf-8")) == now
