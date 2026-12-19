"""How often each call is right: counted on a toy table by hand, and the shipped file against the stored evidence."""
import json
from pathlib import Path

import numpy as np

from cardiosense_ml.evidence import calls as C
from cardiosense_ml.evidence.extract import CALL_CODE

RESULTS = Path(__file__).resolve().parents[1] / "results" / "evidence"


def test_counts_by_hand():
    y = np.array([[1, 0]] * 9 + [[0, 0]] * 11 + [[1, 1]] * 2)
    yes, no, unsure, none = (CALL_CODE[c] for c in ("likely", "unlikely", "can't tell", None))
    k = np.array([[yes, no]] * 12 + [[no, unsure]] * 8 + [[no, none], [unsure, yes]])
    r = C.analyse(["A", "B"], {"A": "Finding A"}, y, k)
    assert r["A"]["name"] == "Finding A" and r["A"]["positives"] == 11
    assert r["A"]["likely"]["calls"] == 12 and r["A"]["likely"]["right"] == 9 and r["A"]["likely"]["share"] == 0.75
    assert r["A"]["unlikely"] == {"calls": 9, "right": 8, "share": None, "ci95": None}  # under 10 calls: not judged
    assert r["A"]["cant_tell"] == {"calls": 1, "had_it": 1}
    assert r["B"]["likely"] == {"calls": 1, "right": 1, "share": None, "ci95": None}
    assert r["B"]["unlikely"]["calls"] == 12 and r["B"]["unlikely"]["share"] == 1.0  # a refused reading is not counted


def test_wilson_interval():
    lo, hi = C.wilson(9, 10)
    assert 0.59 < lo < 0.60 and 0.98 < hi < 0.99 and C.wilson(10, 10)[1] == 1.0


def test_shipped_file_agrees_with_the_failure_gallery():
    """The gallery counted the same misreads by its own code: false alarms, misses and can't-tells must match."""
    mine = json.loads((RESULTS / "call_accuracy.json").read_text())
    gallery = json.loads((RESULTS / "failures.json").read_text())["statements"]
    assert len(mine["statements"]) == 71 and mine["n"] == 2198
    for code, s in mine["statements"].items():
        n = gallery[code]["counts"]
        assert s["positives"] == gallery[code]["positives"], code
        assert s["likely"]["calls"] - s["likely"]["right"] == n["false_alarms"], code
        assert s["unlikely"]["calls"] - s["unlikely"]["right"] == n["missed"], code
        assert s["cant_tell"]["had_it"] == n["cant_tell_positives"], code


def test_the_word_likely_is_earned_on_calibration_calls():
    assert C.word({"calls": 10, "right": 5}) == "likely"
    assert C.word({"calls": 10, "right": 4}) == "possible" and C.word({"calls": 9, "right": 9}) == "possible"
    r = json.loads((RESULTS / "call_accuracy.json").read_text())
    for s in r["statements"].values():
        assert s["word"] == C.word(s["fold9_likely"]), s["code"]
    w = r["wording"]["fold10"]  # the words mean what they say on the test fold
    assert w["likely"]["ci95"][0] > 0.5 > w["possible"]["ci95"][1] and w["likely"]["findings"] + w["possible"]["findings"] == 71


def test_in_testing_only_adds_its_field():
    r = json.loads((RESULTS / "call_accuracy.json").read_text())
    st = [{"code": "AFIB", "call": "likely", "probability": 0.9}, {"code": "3AVB", "call": "likely", "probability": 0.4},
          {"code": "NEW", "call": None, "probability": 0.1}]
    d = {"status": "ok", "model": {"name": "ptbxl71-combined-wander"}, "statements": st}
    got = C.in_testing(r, d)
    assert [{k: v for k, v in s.items() if k != "in_testing"} for s in got["statements"]] == st
    assert "in_testing" not in st[0]  # the reading it was given is not changed
    a, b, new = (s["in_testing"] for s in got["statements"])
    assert a["word"] == "likely" and a["right"] / a["calls"] > 0.9 and b["word"] == "possible" and b["share"] < 0.1
    assert new == {"word": "possible", "right": None, "calls": None, "share": None, "ci95": None}
    light = C.in_testing(r, {**d, "model": {"name": "ptbxl71-light"}})["statements"][0]["in_testing"]
    assert light["word"] == "likely" and light["calls"] is None
    refused = {"status": "refused", "statements": []}
    assert C.in_testing(r, refused) is refused
