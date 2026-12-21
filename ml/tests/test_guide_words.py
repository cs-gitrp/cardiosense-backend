"""CardioBot says "possible", never "likely", for a finding whose "likely" calls were mostly wrong in testing."""
import copy

import pytest

from cardiosense_ml.evidence.calls import earned
from cardiosense_ml.guide import appointment, facts, pipeline, templates
from cardiosense_ml.guide.eval import score

LVH = score.reading("ptbxl00271_lvh")  # likely: ASMI, ISC_; possible: ILBBB, LAO/LAE
CODES = {"ASMI": "likely", "ISC_": "likely", "ILBBB": "possible", "LAO/LAE": "possible"}


def sheet(reading=LVH, **kw):
    return facts.build(reading, lens="me", language="en", **kw)


def test_the_sheet_splits_the_likely_calls_by_the_word_they_earned():
    sh = sheet()
    assert set(sh.likely) == {"ASMI", "ISC_"} and set(sh.possible) == {"ILBBB", "LAO/LAE"}
    for code, word in CODES.items():
        f = sh.statements[code]
        assert (f.call, f.word) == ("likely", word) and sh.slots[sh.call_keys[code]] == word
        e = earned(code, "ptbxl71-combined")
        assert sh.slots[sh.testing_keys[code]] == f"{e['right']} of {e['calls']}"
    assert sh.slots["n1"] == "2"  # findings called likely


def test_the_word_comes_from_our_results_not_from_the_browser():
    r = copy.deepcopy(LVH)
    for s in r["diagnosis"]["statements"]:
        s["in_testing"] = {"word": "likely", "right": 999, "calls": 999}
    sh = sheet(r)
    assert set(sh.possible) == {"ILBBB", "LAO/LAE"} and "999" not in " ".join(sh.slots.values())


@pytest.mark.parametrize("lang", ["en", "hinglish"])
def test_templates_never_call_a_possible_finding_likely(lang):
    sh = facts.build(LVH, lens="me", language=lang)
    for text in (templates.summary(sh, lang), templates.care(sh, lang), templates.finding(sh, "ILBBB", lang)):
        plain, _, unknown, _ = pipeline.render(text, sh)
        assert not unknown and "ncomplete left bundle" in plain and "ossible" in plain
        assert pipeline.wrong_calls(plain, sh) == [], plain
    assert "4 of 15" in pipeline.render(templates.finding(sh, "ILBBB", lang), sh)[0]


def test_an_answer_that_overstates_a_possible_finding_is_rejected():
    sh = sheet()
    name = sh.statements["ILBBB"].name
    for bad in (f"{name} is likely.", f"{name} is present in your reading.", f"{name} is unlikely."):
        assert pipeline.wrong_calls(bad, sh), bad
        if "present" not in bad:
            assert score.invented(bad, "ptbxl00271_lvh"), bad
    for good in (f"The reading called {name} possible.", f"{name} is possible, not likely: often a false alarm."):
        assert not pipeline.wrong_calls(good, sh) and not score.invented(good, "ptbxl00271_lvh"), good
    strong = sh.statements["ASMI"].name
    assert not pipeline.wrong_calls(f"{strong} is likely.", sh)


def test_doctor_questions_ask_about_a_possible_finding_as_a_possible_false_alarm():
    r = copy.deepcopy(LVH)
    r["criteria"] = {"rules": [], "statements": []}
    for s in r["diagnosis"]["statements"]:
        if s["call"] == "likely" and s["code"] != "ILBBB":
            s["call"] = "unlikely"
    qs = [q for q in appointment.questions(r)["questions"] if q["based_on"] == "possible:ILBBB"]
    assert len(qs) == 1 and "possible" in qs[0]["plain"] and "likely" not in qs[0]["plain"]
