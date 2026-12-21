"""A reading refused because the trace could not be read says nothing at all about the heart."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import api.main as m
from cardiosense_ml.guide import questions


@pytest.fixture()
def ecg():
    return m._sample_ecg("ptbxl00218_1avb")  # PR 192 ms, near the limit: noise easily "finds" a long one


def _refuse(monkeypatch, quality="usable"):
    real = m.diagnoser()
    refusing = type("R", (), {"__call__": lambda self, e: {"status": "refused", "reason": "x", "statements": [], "quality": {"verdict": quality},
                                                           "model": {"name": real.primary.bundle["name"]}},
                              "primary": real.primary, "models": real.models, "bundle": real.bundle})()
    monkeypatch.setattr(m, "diagnoser", lambda: refusing)


def _silent(r):
    assert r["measurements"] == m.WITHHELD and r["measured_findings"] == [] and r["heart_age"] is None and r["map"] is None
    assert not [x for x in (r["criteria"] or {}).get("rules", []) if x["status"] == "met"]
    asked = " ".join(q["plain"] for q in questions(json.loads(json.dumps(r)))["questions"])
    assert " ms" not in asked and "bpm" not in asked  # the doctor's questions quote nothing measured


def test_noise_gives_no_numbers(ecg):
    rng = np.random.default_rng(0)
    r = m.analyze(replace(ecg, signal=(ecg.signal + rng.normal(0, 3, ecg.signal.shape)).astype(np.float32)))
    assert r["diagnosis"]["status"] == "refused" and r["quality"]["verdict"] == "unreadable"
    _silent(r)


def test_a_refused_photo_gives_no_numbers(ecg, monkeypatch):
    _refuse(monkeypatch)
    _silent(m.analyze(replace(ecg, source="photo")))


def test_a_clean_recording_no_model_takes_keeps_its_measurements(ecg, monkeypatch):
    _refuse(monkeypatch, "good")
    r = m.analyze(ecg)
    assert r["measurements"]["ok"] and r["measurements"]["pr_ms"] > 150


def test_the_cached_sample_is_not_changed(ecg, monkeypatch):
    _refuse(monkeypatch)
    before = m.inspect(ecg)["measurements"]["pr_ms"]
    m.analyze(replace(ecg, source="photo"))
    assert m.inspect(ecg)["measurements"]["pr_ms"] == before and m.WITHHELD["ok"] is False
