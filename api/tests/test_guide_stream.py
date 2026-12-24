"""POST /v1/guide/chat/stream: say what is happening while a person waits, without showing them unchecked words.

The point of these checks is the second half. The guide replaces a sentence that fails its checks, so streaming the
model's draft would show somebody words that are about to be withdrawn, about their own heart. The stream therefore
carries stage ids and one finished answer - and a test here fails if any answer text ever appears in a stage event.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api import guide as guide_api
from api import main
from cardiosense_ml.guide.pipeline import STAGES


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def reading(client):
    r = client.get("/v1/samples/ptbxl00057_norm/analyze")
    if r.status_code != 200:
        pytest.skip("no demo reading on this checkout")
    return r.json()


def events(client, body) -> list[tuple[str, dict]]:
    """Every (event, data) pair the stream sent, in order."""
    out, name = [], None
    with client.stream("POST", "/v1/guide/chat/stream", json=body) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers.get("cache-control") == "no-store"
        for line in r.iter_lines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and name:
                out.append((name, json.loads(line.split(":", 1)[1].strip() or "{}")))
    return out


def ask(what: str, reading: dict) -> dict:
    return {"reading": reading, "messages": [{"role": "user", "content": what}], "lens": "me"}


# ------------------------------------------------------------------- the shape of the stream

def test_the_stream_ends_with_one_answer_and_a_done(client, reading):
    got = events(client, ask("what medicine should I take?", reading))   # a refusal: no model needed
    names = [n for n, _ in got]
    assert names[-1] == "done"
    assert names.count("answer") == 1
    assert names.index("answer") == len(names) - 2


def test_the_stages_are_only_ones_it_promised(client, reading):
    got = events(client, ask("what medicine should I take?", reading))
    stages = [d["stage"] for n, d in got if n == "stage"]
    assert stages, "no stages were reported"
    assert all(s in STAGES for s in stages), stages
    assert stages[0] == "urgent"                      # urgent always comes first
    assert stages == sorted(stages, key=STAGES.index)  # and they only ever move forwards


def test_no_stage_event_carries_a_word_of_the_answer(client, reading):
    """The whole reason the draft is not streamed."""
    got = events(client, ask("what medicine should I take?", reading))
    answer = next(d for n, d in got if n == "answer")
    words = {w for w in (answer["answer"] or "").split() if len(w) > 4}
    for name, data in got:
        if name == "stage":
            assert set(data) == {"stage"}, data
            assert not (words & set(str(data).split())), data


def test_the_streamed_answer_is_the_same_as_the_plain_one(client, reading):
    """A person must not get a different answer for having watched it arrive. Asked on a deterministic path (a
    refusal), so no free model is involved."""
    body = ask("what medicine should I take?", reading)
    streamed = next(d for n, d in events(client, body) if n == "answer")
    plain = client.post("/v1/guide/chat", json=body).json()
    for key in ("kind", "answer", "citations", "flags", "chips", "language"):
        assert streamed[key] == plain[key], key


def test_an_urgent_message_streams_and_still_gets_the_emergency_answer(client, reading):
    got = events(client, ask("I have crushing chest pain right now", reading))
    answer = next(d for n, d in got if n == "answer")
    assert answer["kind"] == "emergency" and answer["flags"]["red_flag"] is True
    assert "112" in answer["answer"]
    assert [d["stage"] for n, d in got if n == "stage"] == ["urgent"]   # nothing else ran, and nothing else should


def test_a_greeting_needs_no_reading_and_still_streams(client):
    got = events(client, {"messages": [], "lens": "me"})
    assert [n for n, _ in got][-1] == "done"
    assert next(d for n, d in got if n == "answer")["kind"] == "greeting"


# ------------------------------------------------------------------------ when it goes wrong

def test_a_failure_becomes_an_error_event_and_the_stream_still_closes(client, reading, monkeypatch):
    """A half-open stream leaves a spinner turning for ever; a person must be told to try again."""
    def boom(*a, **k):
        raise RuntimeError("the provider exploded")

    monkeypatch.setattr(guide_api, "chat", boom)
    got = events(client, ask("what does my heart rate mean?", reading))
    names = [n for n, _ in got]
    assert "error" in names and names[-1] == "done" and "answer" not in names
    err = next(d for n, d in got if n == "error")
    assert "try asking again" in err["error"]
    assert "exploded" not in str(err)          # the reason is logged, not shown


def test_the_error_says_the_reading_is_unharmed(client, reading, monkeypatch):
    monkeypatch.setattr(guide_api, "chat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    err = next(d for n, d in events(client, ask("what does my heart rate mean?", reading)) if n == "error")
    assert "unchanged" in err["error"]
