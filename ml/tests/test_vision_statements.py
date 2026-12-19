"""Paper ECG translator dictionary: matching (exact, case, fuzzy, qualifiers, combined lines, unknown) and the
dictionary's own rules (valid PTB-XL codes, both languages, no diagnosis wording)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cardiosense_ml.vision.statements import dictionary, looks_like_statement, match, normalise

PARTIAL = Path(__file__).resolve().parents[1] / "registry" / "ptbxl71-partial-v1" / "bundle.json"


@pytest.mark.parametrize("text,code", [
    ("Sinus rhythm", "SINUS_RHYTHM"),
    ("Normal sinus rhythm", "SINUS_RHYTHM"),
    ("Borderline ECG", "BORDERLINE_ECG"),
    ("Abnormal ECG", "ABNORMAL_ECG"),
    ("Otherwise normal ECG", "OTHERWISE_NORMAL"),
    ("Septal infarct, age undetermined", "SEPTAL_INFARCT_AU"),
    ("Septal infarct , age undetermined", "SEPTAL_INFARCT_AU"),
    ("Nonspecific ST-T abnormality", "NONSPECIFIC_STT"),
    ("Non-specific ST and T wave abnormality", "NONSPECIFIC_STT"),
    ("Left axis deviation", "LAD"),
    ("Right bundle branch block", "RBBB"),
    ("Atrial fibrillation with rapid ventricular response", "AFIB"),
    ("Prolonged QT", "LONG_QT"),
    ("T wave abnormality, consider lateral ischemia", "T_ABNORMAL_ISCHEMIA"),
])
def test_exact(text, code):
    r = match(text)
    assert r["matched"] == code and r["match_score"] == 1.0 and r["plain"]["en"] and r["plain"]["hinglish"]


def test_case_and_decoration():
    for t in ("SINUS RHYTHM", "*** Borderline ECG ***", "- abnormal ecg -", "  sinus   rhythm  "):
        assert match(t)["matched"] in ("SINUS_RHYTHM", "BORDERLINE_ECG", "ABNORMAL_ECG"), t


def test_fuzzy_ocr_slips():
    assert match("Sinus rhythrn")["matched"] == "SINUS_RHYTHM"           # rn for m
    assert match("Borderline EGG")["matched"] == "BORDERLINE_ECG"
    assert match("Left ventricuiar hypertrophy")["matched"] == "LVH"
    assert match("Sinus rhythrn")["match_score"] < 1.0


def test_qualifier_is_reported():
    r = match("Possible Left atrial enlargement")
    assert r["matched"] == "LAE" and r["machine_unsure"] == "possible" and r["ptbxl"] == "LAO/LAE"
    assert match("Probable left ventricular hypertrophy")["machine_unsure"] == "probable"
    assert match("Cannot rule out Septal infarct")["matched"] == "SEPTAL_INFARCT_AU"


def test_combined_line_is_split():
    r = match("Sinus rhythm with 1st degree A-V block")
    assert r["matched"] == "SINUS_RHYTHM"
    assert [p["matched"] for p in r["parts"]] == ["SINUS_RHYTHM", "FIRST_DEGREE_AVB"]
    r = match("Sinus bradycardia with occasional premature ventricular complexes")
    assert [p["matched"] for p in r["parts"]] == ["SINUS_BRADY", "PVC"]


def test_unknown_is_verbatim():
    for t in ("Patient moved during recording", "Repeat after 2 weeks"):
        r = match(t)
        assert r["matched"] is None and r["plain"] is None and r["text"] == t and r["parts"] == []


def test_overrule_numbers_carry_their_source():
    r = match("Anterior infarct, age undetermined")
    assert r["overrule"]["rate"] == pytest.approx(0.446)
    assert "product-research" in r["overrule"]["reference"] and r["overrule"]["reference_status"] == "secondary"
    assert match("Prolonged QT")["overrule"]["source"] == "ge12sl_159630"
    assert dictionary()["general_overrule"]["rate"] == pytest.approx(0.313)


def test_urgent_entries_say_112():
    for t in ("Acute MI", "ST elevation"):
        r = match(t)
        assert r["urgent"] and "112" in r["plain"]["en"] and "112" in r["plain"]["hinglish"]


def test_dictionary_rules():
    d = dictionary()
    codes = [e["code"] for e in d["entries"]]
    assert len(codes) == len(set(codes)) and len(codes) >= 50
    served = {s["code"] for s in json.loads(PARTIAL.read_text())["statements"]} if PARTIAL.exists() and \
        not PARTIAL.read_bytes().startswith(b"version https://git-lfs") else None
    for e in d["entries"]:
        assert e["phrases"] and e["en"] and e["hinglish"], e["code"]
        if served is not None and e["ptbxl"] is not None:
            assert e["ptbxl"] in served, e["code"]
        # calm and never a diagnosis: no "you have", no certainty about disease
        assert not re.search(r"\byou have (a |an )?(heart|disease|block|infarct|attack)|\bconfirms?\b|\bdefinitely\b", e["en"], re.I), e["code"]
        for ph in e["phrases"]:  # every wording finds its own entry (or one with the same PTB-XL code)
            m = match(ph)
            assert m["matched"] == e["code"] or m["ptbxl"] == e["ptbxl"], (ph, m["matched"])
        if e.get("overrule"):
            assert e["overrule"]["source"] in d["overrule_sources"]


def test_normalise_and_statement_shape():
    assert normalise("1st degree A-V block") == "first degree av block"
    assert normalise("Non-specific ST T changes") == "nonspecific st-t changes"
    assert looks_like_statement("Sinus rhythm") and not looks_like_statement("12345 678")


def test_a_line_whose_spaces_ocr_dropped_still_splits_into_known_statements():
    from cardiosense_ml.vision.statements import match

    r = match("Sinusrhythmwith1stdegreeA-Vblock")
    assert r["matched"] is not None and len(r["parts"]) == 2
    assert all(p["matched"] for p in r["parts"])


def test_squashed_splitting_never_matches_a_word_that_only_contains_with():
    from cardiosense_ml.vision.statements import match

    assert match("Withoutanychangeswhatsoever")["matched"] is None
