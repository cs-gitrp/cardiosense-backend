"""The camera coach bundle the browser downloads: it says what it is, and it is what it says.

This model runs in the visitor's browser, not here, so the API never loads it and no endpoint can catch a mismatch.
These checks are the only thing standing between a bad copy and every visitor, which is why they are about identity
(the hash) and about honesty (what the bundle claims it may do).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "ml" / "registry" / "camera-coach-v1"
RESULTS = ROOT / "ml" / "results" / "coach" / "results.json"


def _real(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(not _real(BUNDLE / "coach.onnx"),
                                reason="the coach model (git LFS) is not checked out")


@pytest.fixture(scope="module")
def card() -> dict:
    return json.loads((BUNDLE / "bundle.json").read_text(encoding="utf-8"))


def test_the_model_is_the_one_the_bundle_names(card):
    raw = (BUNDLE / "coach.onnx").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == card["model"]["sha256"]
    assert len(raw) == card["model"]["bytes"]


def test_the_bundle_says_the_float_model_ships_because_int8_failed(card):
    """int8 scored 0.269 against the float model where 0.99 was required. The browser pays 8 MB for that, and the
    bundle must not pretend otherwise."""
    assert card["model"]["int8"] is False
    assert card["model"]["bytes"] > 5_000_000


def test_the_bundle_refuses_to_claim_the_layout(card):
    """Layout and turn failed their 90% bar (D2 84.0%, PM 88.3%), so the browser must not offer them. The flag is
    here so the website gates on the bundle rather than on anybody's memory."""
    assert card["layout_ships"] is False
    assert card["score_ships"] is True


def test_the_bundle_carries_the_thresholds_the_study_fixed(card):
    assert card["threshold_db"] == pytest.approx(7.1)
    assert card["usable_db"] == pytest.approx(6.0)
    assert card["threshold_db"] > card["usable_db"]       # it accepts only frames with room to spare


def test_the_bundle_agrees_with_the_study_it_came_from(card):
    """One number, one place: the bundle's evidence must be the test's own."""
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    test = res["arms"]["shipped"]["test"]
    assert card["code"] == res["code"]
    assert card["score_ships"] is test["score_ships"]
    assert card["layout_ships"] is test["layout_ships"]
    assert card["threshold_db"] == pytest.approx(res["arms"]["shipped"]["threshold"])
    for source, ev in card["evidence"].items():
        got = test["sources"][source]["tracking"]
        assert ev["n"] == got["n"], source
        assert ev["spearman"] == pytest.approx(got["spearman"]), source


def test_the_browser_gets_fixtures_to_check_its_own_answer(card):
    """The browser runs this model itself; without a known input and answer it cannot tell a broken download or a
    runtime that computes differently from a working one."""
    files = sorted(p.name for p in (BUNDLE / "fixtures").iterdir())
    assert any(n.endswith("_frame.png") for n in files)
    assert any(n.endswith("_detail.png") for n in files)
    assert any(n.endswith(".json") for n in files), files
