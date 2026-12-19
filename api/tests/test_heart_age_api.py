"""Heart age in the API: a new field on full 12-lead readings that never changes another field or fails the reading.
The real model is checked against golden values in test_production_bundles.py; here a stand-in model is served."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api.main as m

client = TestClient(m.create_app())
RESULT = {"estimate_years": 53, "interval_90": [38, 67], "calibrated_on": "17,000 held-out CODE-15% ECGs (Brazil)",
          "coverage_test": 0.901, "model": {"name": "heart-age", "version": "1.0.0"}, "note": "A range."}


class FakeHeartAge:
    bundle = {"name": "heart-age", "version": "1.0.0", "note": "A range.", "card": {"limits": ["x"]},
              "results": {"test": {"overall": {"coverage": 0.901}}}, "secret_internal": 1}

    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def __call__(self, ecg):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return dict(RESULT)

    def session(self):
        return object()


@pytest.fixture()
def full(monkeypatch):
    """Treat the pilot bundle's readings as full 12-lead combined readings (the only ones that get heart age)."""
    name = m.diagnoser().primary.bundle["name"]
    monkeypatch.setattr(m, "MAP_BUNDLE", name)
    monkeypatch.setattr(m, "_map_applies", lambda reg, ecg: True)
    monkeypatch.setattr(m, "map_placer", lambda: None)
    fake = FakeHeartAge()
    monkeypatch.setattr(m, "heart_age_model", lambda: fake)
    return fake


def test_full_readings_gain_heart_age_and_nothing_else(full, monkeypatch):
    ecg = m._sample_ecg("ptbxl00057_norm")
    with_age = m.analyze(ecg)
    assert with_age["heart_age"] == RESULT and full.calls == 1
    monkeypatch.setattr(m, "reading_heart_age", lambda *a: None)
    without = m.analyze(ecg)
    assert {k: v for k, v in with_age.items() if k != "heart_age"} == \
           {k: v for k, v in without.items() if k != "heart_age"}


def test_heart_age_never_fails_the_reading(full, monkeypatch):
    good = m.analyze(m._sample_ecg("ptbxl00057_norm"))
    monkeypatch.setattr(m, "heart_age_model", lambda: FakeHeartAge(fail=True))
    r = m.analyze(m._sample_ecg("ptbxl00057_norm"))
    assert r["heart_age"] is None and r["diagnosis"] == good["diagnosis"] and r["criteria"] == good["criteria"]
    monkeypatch.setattr(m, "heart_age_model", lambda: None)  # no bundle on this server
    assert m.analyze(m._sample_ecg("ptbxl00057_norm"))["heart_age"] is None


def test_no_heart_age_for_other_readings(full, monkeypatch):
    monkeypatch.setattr(m, "_map_applies", lambda reg, ecg: False)  # e.g. a 6-s or limb-lead recording
    assert m.analyze(m._sample_ecg("ptbxl00057_norm"))["heart_age"] is None and full.calls == 0
    monkeypatch.setattr(m, "_map_applies", lambda reg, ecg: True)
    monkeypatch.setattr(m, "MAP_BUNDLE", "ptbxl71-combined")  # read by another bundle than the combined one
    assert m.analyze(m._sample_ecg("ptbxl00057_norm"))["heart_age"] is None


def test_no_heart_age_for_refused_readings(full, monkeypatch):
    ecg = m._sample_ecg("ptbxl00057_norm")
    real = m.diagnoser()
    refusing = type("R", (), {"__call__": lambda self, e: {"status": "refused", "reason": "x", "statements": [],
                                                           "model": {"name": real.primary.bundle["name"]}},
                              "primary": real.primary, "models": real.models, "bundle": real.bundle})()
    monkeypatch.setattr(m, "diagnoser", lambda: refusing)
    assert m.analyze(ecg)["heart_age"] is None


def test_a_recording_heart_age_cannot_read_gives_null(full, monkeypatch):
    """The real wrapper refuses a 6-s recording (ECGFounder reads 10 s): null, and the reading goes on."""
    from dataclasses import replace

    from cardiosense_ml.heart_age import HeartAge

    class Refuses(HeartAge):
        def __init__(self):
            pass

    monkeypatch.setattr(m, "heart_age_model", lambda: Refuses())
    e = m._sample_ecg("ptbxl00057_norm")
    r = m.analyze(replace(e, signal=e.signal[:3000]))
    assert r["heart_age"] is None and r["diagnosis"]["status"] in ("ok", "refused")


def test_the_pilot_server_has_no_heart_age_and_says_so():
    """The test server reads with the pilot bundle: the field is there and null."""
    r = client.get("/v1/samples/ptbxl00057_norm/analyze").json()
    assert "heart_age" in r and r["heart_age"] is None


def test_heart_age_card(monkeypatch):
    monkeypatch.setattr(m, "heart_age_model", lambda: None)
    r = client.get("/v1/heart-age/model")
    assert r.status_code == 503 and "not available" in r.json()["error"]
    monkeypatch.setattr(m, "heart_age_model", lambda: FakeHeartAge())
    card = client.get("/v1/heart-age/model").json()
    assert card["card"]["limits"] == ["x"] and "secret_internal" not in card


def test_missing_bundle_is_none_not_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "HEART_AGE_DIR", tmp_path / "nope")
    m.heart_age_model.cache_clear()
    try:
        assert m.heart_age_model() is None
    finally:
        m.heart_age_model.cache_clear()


def test_no_heart_age_from_photos_or_for_children(full):
    from dataclasses import replace

    e = m._sample_ecg("ptbxl00057_norm")
    assert m.analyze(replace(e, source="photo"))["heart_age"] is None
    assert m.analyze(replace(e, age=12))["heart_age"] is None
    assert full.calls == 0
    assert m.analyze(replace(e, age=40))["heart_age"] == RESULT


def test_a_refused_reading_does_not_wait_for_the_side_results():
    import time
    from concurrent.futures import Future

    t = time.monotonic()
    refused = {"status": "refused", "model": {"name": m.MAP_BUNDLE}}
    assert m.reading_map(Future(), refused) is None and m.reading_heart_age(Future(), refused) is None
    late = {"status": "ok", "model": {"name": m.MAP_BUNDLE}}  # and both share one deadline
    assert m.reading_heart_age(Future(), late, time.monotonic() - 1) is None
    assert time.monotonic() - t < 2
