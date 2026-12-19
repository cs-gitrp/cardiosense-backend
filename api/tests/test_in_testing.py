"""The reading says what each "likely" was worth in testing, and changes nothing else."""
from __future__ import annotations

import json

import api.main as m
from cardiosense_ml.evidence import calls


def test_every_statement_says_what_its_likely_was_worth(monkeypatch):
    ecg = m._sample_ecg("ptbxl00057_norm")
    got = m.analyze(ecg)
    st = got["diagnosis"]["statements"]
    assert st and all(s["in_testing"]["word"] in ("likely", "possible") for s in st)
    assert json.dumps(got, allow_nan=False)
    monkeypatch.setattr(m, "with_testing", lambda d: d)
    plain = m.analyze(ecg)
    assert [{k: v for k, v in s.items() if k != "in_testing"} for s in st] == plain["diagnosis"]["statements"]
    assert {k: v for k, v in got.items() if k != "diagnosis"} == {k: v for k, v in plain.items() if k != "diagnosis"}


def test_the_reading_survives_without_the_results_file(monkeypatch):
    d = {"status": "ok", "model": {"name": "x"}, "statements": [{"code": "AFIB", "call": "likely"}]}
    monkeypatch.setattr(calls, "shipped", lambda: None)
    assert m.with_testing(d) is d
    monkeypatch.setattr(calls, "shipped", lambda: {"broken": 1})
    assert m.with_testing(d) is d
