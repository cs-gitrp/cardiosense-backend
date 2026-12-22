"""The "council" field and its card: only its own field, a reason where it does not apply, and never a failed reading."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as m
from api import council

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def client():
    return TestClient(m.create_app())


def test_outside_full_combined_readings_it_says_why(client):
    r = client.get("/v1/samples/ptbxl00057_norm/analyze").json()["council"]  # the tests' small pilot bundle
    assert r["available"] is False and "12-lead" in r["reason"] and r["findings"] == []


def test_refused_and_unavailable_readings():
    f = lambda d, s=None: council.finish(s, d, {}, "ptbxl71-combined")
    assert "no reading" in f({"status": "refused", "model": {"name": "ptbxl71-combined"}})["reason"]
    assert "No model" in f({"status": "unavailable"})["reason"]


class _Done:
    def __init__(self, v):
        self.v = v

    def result(self, timeout=None):
        if isinstance(self.v, Exception):
            raise self.v
        return self.v


@pytest.mark.parametrize("value,said", [(None, "not available"), (RuntimeError("x"), "could not be computed"),
                                        (TimeoutError(), "could not be computed")])
def test_a_missing_or_broken_reader_never_fails_the_reading(value, said):
    ok = {"status": "ok", "model": {"name": "ptbxl71-combined-wander"}, "statements": []}
    r = council.finish(_Done(value), ok, {}, "ptbxl71-combined")
    assert r["available"] is False and said in r["reason"]


def test_the_card(client, monkeypatch):
    f = council.CLASSICAL_DIR / "model.onnx"
    if f.exists() and not f.read_bytes()[:40].startswith(b"version https://git-lfs"):
        c = client.get("/v1/council/model").json()
        assert {"statements", "not_shown", "rules", "test", "council", "note", "method"} <= set(c)
        assert c["council"]["model_likely"]["agree"]["n"] > 0 and c["test"]["macro"]["deep"]
    monkeypatch.setattr(council, "classical_reader", lambda: None)
    assert client.get("/v1/council/model").status_code == 503
