"""GET /v1/research: the register resolves to the real results files, and failures cannot quietly leave it.

The register holds pointers, not numbers, so these checks are about the pointers: every one of them must resolve to a
single figure in a file under ml/results. A broken pointer fails here rather than showing a blank on the page.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main, research

ROOT = Path(__file__).resolve().parents[2]
STATUSES = {"running", "passed", "failed", "not_adopted", "partial"}


@pytest.fixture(scope="module")
def desk():
    with TestClient(main.app) as c:
        r = c.get("/v1/research")
    if r.status_code == 503:
        pytest.skip("this checkout has no research register")
    assert r.status_code == 200, r.text
    return r.json()


# -------------------------------------------------------------------------------- every number comes from a file

def test_every_pointer_resolves_to_a_real_figure(desk):
    """The whole point of pointers: a number on the page exists once, in the results file that produced it."""
    broken = [(e["id"], label, v["at"]) for e in desk["experiments"]
              for label, v in e["numbers"].items() if v.get("missing")]
    assert not broken, f"pointers that do not resolve: {broken}"


def test_every_figure_says_where_it_came_from(desk):
    for e in desk["experiments"]:
        for label, v in e["numbers"].items():
            assert v["from"].startswith("ml/results/"), (e["id"], label)
            assert v["at"], (e["id"], label)
            assert isinstance(v["value"], (int, float, str, bool)), (e["id"], label, v["value"])


def test_the_register_itself_holds_no_numbers():
    """If a value were ever written into the register, there would be two copies and one could go stale."""
    raw = json.loads(research.REGISTER.read_text(encoding="utf-8"))
    for e in raw["experiments"]:
        for label, pointer in (e.get("numbers") or {}).items():
            assert isinstance(pointer, str), f"{e['id']}/{label} holds {pointer!r}, not a pointer"
            name, _, path = pointer.partition(":")
            assert name.endswith(".json") and path, (e["id"], label, pointer)


def test_a_pointer_into_a_missing_file_is_reported_not_invented(monkeypatch, tmp_path):
    monkeypatch.setattr(research, "RESULTS", tmp_path)
    research._results_file.cache_clear()
    try:
        got = research.resolve("nothing_here.json:a.b")
        assert got == {"value": None, "missing": True, "from": "ml/results/nothing_here.json", "at": "a.b"}
    finally:
        research._results_file.cache_clear()


def test_a_pointer_that_names_a_branch_is_not_served_as_a_number():
    """"file:test" would be a whole block. A figure is a leaf or it is missing."""
    assert research.resolve("lead_reversal.json:test")["missing"] is True
    assert research.resolve("lead_reversal.json:test.caught_LA-RA")["value"] > 0


def test_a_list_can_be_indexed(desk):
    """wander_training's figures are positions in a list of wander levels."""
    assert research.resolve("wander_training.json:macro_auc.served.0")["value"] > 0.9
    assert research.resolve("wander_training.json:macro_auc.served.99")["missing"] is True


# ------------------------------------------------------------------------------------- what each card must carry

def test_every_experiment_is_whole(desk):
    for e in desk["experiments"]:
        assert e["id"] and e["question"].endswith("?"), e["id"]
        assert e["status"] in STATUSES, (e["id"], e["status"])
        assert e["ships"] in (True, False, None), e["id"]
        assert len(e["rule"]) > 40 and e["rule_source"], e["id"]
        assert e["rule_written"] and len(e["rule_written"]) == 10, e["id"]
        assert len(e["result"]) > 40, e["id"]


def test_a_finished_experiment_says_whether_it_ships(desk):
    for e in desk["experiments"]:
        if e["status"] == "running":
            assert e["ships"] is None, f"{e['id']} is still running but claims to ship or not"
        else:
            assert e["ships"] is not None, f"{e['id']} has finished but does not say whether it is in the product"


def test_a_finished_experiment_names_its_results_file_and_has_figures(desk):
    for e in desk["experiments"]:
        if e["status"] == "running":
            continue
        assert e["results_file"], e["id"]
        assert (ROOT / e["results_file"]).exists(), (e["id"], e["results_file"])
        assert e["numbers"], f"{e['id']} has finished but shows no figures"


def test_every_findings_heading_exists_in_the_log(desk):
    log = (ROOT / "ml" / "FINDINGS.md").read_text(encoding="utf-8")
    for e in desk["experiments"]:
        if e.get("findings_heading"):
            assert e["findings_heading"] in log, e["id"]


# ------------------------------------------------------------------------------ failures stay on the page

def test_the_failures_cannot_quietly_leave_the_register(desk):
    """The one kind of drift worth failing a build over: a research page that only shows what worked is advertising.
    These ids stay, whatever else changes."""
    raw = json.loads(research.REGISTER.read_text(encoding="utf-8"))
    have = {e["id"] for e in desk["experiments"]}
    for must in raw["must_keep"]:
        assert must in have, f"{must} has been dropped from the research register"


def test_the_register_still_shows_things_that_did_not_work(desk):
    did_not = [e["id"] for e in desk["experiments"] if e["status"] in ("failed", "not_adopted")]
    assert len(did_not) >= 4, f"only {did_not} did not work; failures are being left out"
    for e in desk["experiments"]:
        if e["status"] in ("failed", "not_adopted"):
            assert e["ships"] is False, f"{e['id']} did not work yet claims to be in the product"


# ------------------------------------------------------------------------------------------ the rest of the desk

def test_the_desk_carries_the_findings_log_and_its_own_caveat(desk):
    assert desk["findings"] and desk["findings"].startswith("# Findings log")
    assert desk["findings_entries"] >= 30
    assert "written by hand" in desk["how_this_is_made"]
    assert desk["commit"]


def test_a_server_without_the_register_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(research, "REGISTER", tmp_path / "gone.json")
    research.register.cache_clear()
    try:
        with TestClient(main.app) as c:
            r = c.get("/v1/research")
        assert r.status_code == 503 and "not on this server" in r.json()["error"]
    finally:
        research.register.cache_clear()


# ------------------------------------------------- a label has to describe the figure it points at, not any figure

def test_a_label_that_names_a_countable_thing_never_points_at_a_share(desk):
    """`share_refused` is 1.0 because every photograph was refused, not because one was. A label reading
    "ordinary photographs refused" beside 1.0 says the opposite of the truth, and nothing failed when it did.

    Three figures on this register have carried a label that contradicted the number it named, every one caught by
    a person re-reading rather than by a test. This is the part of that which can be tested: the results file
    already says what kind of figure each is, so a label naming a countable thing must not name a share.
    """
    import re

    countable = re.compile(r"^(how many|number of|\w+ )?(images?|lines?|photographs?|records?|pages?|strips?|"
                           r"findings?|statements?|readings?|beats?|codes?|experiments?)\b", re.I)
    ratio = re.compile(r"\b(share|proportion|percent|percentage|%|how often|rate|fraction|out of)\b", re.I)
    bad = [f"{e['id']}: {label!r} -> {v['value']} (the file calls it a {v['kind']})"
           for e in desk["experiments"] for label, v in e["numbers"].items()
           if v.get("kind") == "share" and countable.match(label) and not ratio.search(label)]
    assert not bad, "a label names a countable thing but points at a share:\n  " + "\n  ".join(bad)


def test_a_count_label_never_points_at_a_share_and_the_reverse(desk):
    for e in desk["experiments"]:
        for label, v in e["numbers"].items():
            if v.get("kind") == "count":
                assert not __import__("re").search(r"\b(share|proportion|percent|how often)\b", label, 2), \
                    f"{e['id']}: {label!r} says share but the figure is a count ({v['value']})"


def test_every_figure_says_what_kind_it_is(desk):
    """So a page never has to guess whether 0.99 is 99% of the time or the number 0.99."""
    kinds = {v.get("kind") for e in desk["experiments"] for v in e["numbers"].values() if not v.get("missing")}
    assert kinds and kinds <= {"share", "count", "score", "measurement", "flag"}, kinds


def test_the_bar_a_card_shows_is_the_bar_its_rule_states(desk):
    """The filtering card showed 95% as "the bar it had to meet" while its own rule said 90%: the pointer led to the
    reading bar, a real number in the right file. The rule is on the same card, so the two can be held together."""
    import re

    checked = 0
    for e in desk["experiments"]:
        for label, v in e["numbers"].items():
            if not label.startswith("the bar"):
                continue
            x, checked = v["value"], checked + 1
            said = (f"{x:g} mm",) if label.endswith("mm") else (f"{round(x * 100, 6):g}%", f"at most {x:g}")
            assert any(re.search(rf"(?<![\d.]){re.escape(t)}", e["rule"]) for t in said), \
                f"{e['id']}: {label!r} is {x}, which its rule never states"
    assert checked >= 6


def test_every_number_between_0_and_1_has_been_looked_up_not_guessed(desk):
    """0.8898 of arm swaps caught is a share; 0.8898 as an AUC is not. The value cannot say, and guessing called
    fifteen shares scores. A new name in the register has to be added to SHARES or SCORES by someone who checked."""
    bars = {(e["id"], label) for e in desk["experiments"] for label, v in e["numbers"].items() if "bar_for" in v}
    unknown = []
    for e in desk["experiments"]:
        for label, v in e["numbers"].items():
            leaf = next(p for p in reversed(v["at"].split(".")) if not p.lstrip("-").isdigit()).lower()
            if v["kind"] == "score" and leaf not in research.SCORES and (e["id"], label) not in bars:
                unknown.append(f"{e['id']}: {label!r} ({leaf}) = {v['value']}")
    assert not unknown, "say in api/research.py whether each is a share or a score:\n  " + "\n  ".join(unknown)
    assert not research.SHARES & research.SCORES


def test_a_bar_is_the_same_kind_of_number_as_what_it_judges(desk):
    """Otherwise a page writes "81%" beside "0.95"."""
    for e in desk["experiments"]:
        for label, v in e["numbers"].items():
            if label.startswith("the bar"):
                assert v.get("bar_for"), f"{e['id']}: the register does not say what {label!r} judges"
            for judged in v.get("bar_for", []):
                assert e["numbers"][judged]["kind"] == v["kind"], f"{e['id']}: {label!r} and {judged!r}"
        assert "bars" not in e                              # it travels on the figure, not beside it
