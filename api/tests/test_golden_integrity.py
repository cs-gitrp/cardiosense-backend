"""The golden readings, checked without the models: this is the part CI can do.

`test_production_bundles.py` recomputes every demo reading and compares it against `data/served_golden.json`, which is
the real guard - but it skips wherever the production bundles are not checked out, and CI pulls every LFS file EXCEPT
those bundles on purpose: they come to about 400 MB, against a 1 GB free LFS allowance for the month. So on CI the
recomputation never runs, and until now neither did anything else about the golden file. Everything here needs only
two plain JSON files, so it runs everywhere:

- the pinned expectations were not quietly edited (the hash chain below),
- every demo has a pinned reading, so a new demo cannot arrive without one,
- each case still looks like a reading at all.

What this deliberately does NOT do is tell you the readings are still right. Only the recomputation does that, and it
runs on this machine on every commit through the pre-commit hook.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "data" / "served_golden.json"
SAMPLES = ROOT / "ml" / "samples" / "index.json"

# A case key is a demo's name, or a routing variant of one ("light:", "partial:" - the smaller bundles).
VARIANTS = ("light:", "partial:")
FIELDS = {"call", "model", "p", "routed", "status", "criteria", "map", "council", "twin", "heart_age"}
CALLS = {"likely", "unlikely", "can't tell"}   # the three answers a reading may give, per finding
STATUSES = {"ok", "caution"}

# SHA-256 of the golden file as it was before each thing was added to it, every case without that field. A change to
# any reading that was already pinned breaks these; adding a new field to every case does not.
BEFORE = {
    "criteria": ("b54c5ee3db4b06d333a46daa1ce4d65f80031d0e91183cf6698301b8e0f4b0b5",
                 {"criteria", "map", "heart_age", "council", "twin"}),
    "map": ("c31751d4df768b528d4e50eb5c8d45c638aeb0d443b63cbeb1f1ff1576b1608d",
            {"map", "heart_age", "council", "twin"}),
    "heart_age": ("934e3a1c7015f179d64d8c8398aee335d3f1bae6f28d88eb33b665ecb921dca1",
                  {"heart_age", "council", "twin"}),
    "council": ("eddcef61fb2775029b149cb05c3ba3073bdd9b5f3a5bf267b8d31b9df49d3421", {"council", "twin"}),
    "twin": ("faa147695bbcb7021f64d9680f64b4e9f27b91d6a21de221a557acc8d5afc73a", {"twin"}),
}


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _sha(want: dict, drop: set[str]) -> str:
    before = {k: {f: v for f, v in case.items() if f not in drop} for k, case in want.items()}
    return hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("added", list(BEFORE))
def test_a_reading_that_was_already_pinned_has_not_changed(golden, added):
    """The golden file grew by adding fields, never by editing a reading it already held. If this fails, either a
    reading changed - which is the thing to look at - or a field was added without recording the hash before it."""
    digest, drop = BEFORE[added]
    assert _sha(golden, drop) == digest, (
        f"the golden readings differ from what they were before {added!r} was added. If a reading really should "
        f"change, say so in the commit and update this hash deliberately; do not regenerate the file to make this pass."
    )


def test_every_case_still_looks_like_a_reading(golden):
    for key, case in golden.items():
        assert set(case) == FIELDS, key
        assert isinstance(case["model"], str) and case["model"], key
        assert case["status"] in STATUSES, (key, case["status"])
        assert isinstance(case["routed"], bool), key
        assert case["p"] and case["call"].keys() == case["p"].keys(), key
        for code, p in case["p"].items():
            assert isinstance(p, (int, float)) and 0.0 <= p <= 1.0, (key, code, p)
            assert case["call"][code] in CALLS, (key, code, case["call"][code])


def test_every_case_answers_about_the_same_findings(golden):
    """All 71 statements, in every case: a reading that quietly stopped answering about one would show up here."""
    codes = {frozenset(case["p"]) for case in golden.values()}
    assert len(codes) == 1, "the cases do not all cover the same findings"
    assert len(next(iter(codes))) == 71


def test_every_demo_has_a_pinned_reading(golden):
    """A demo added without one would be served to people with nothing guarding what it says."""
    demos = {s["name"] for s in json.loads(SAMPLES.read_text(encoding="utf-8"))}
    assert demos, "no demos in ml/samples/index.json"
    missing = sorted(demos - set(golden))
    assert not missing, f"these demos have no golden reading: {missing}"


def test_every_pinned_reading_belongs_to_a_demo(golden):
    """And the other way round: a pinned reading for a demo that no longer exists is checking nothing."""
    demos = {s["name"] for s in json.loads(SAMPLES.read_text(encoding="utf-8"))}
    for key in golden:
        name = key.split(":", 1)[1] if ":" in key else key
        assert name in demos, f"golden case {key!r} is not a demo any more"
        if ":" in key:
            assert key.split(":")[0] + ":" in VARIANTS, key


def test_the_recomputation_still_exists_and_names_how_to_rewrite_it():
    """This file only guards the numbers; if the test that produces them is ever dropped, the guard means little."""
    src = (Path(__file__).parent / "test_production_bundles.py").read_text(encoding="utf-8")
    assert "def test_served_outputs_match_the_golden_readings" in src
    assert "--write" in src      # the deliberate way to rewrite the file
