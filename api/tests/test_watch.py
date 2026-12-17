"""POST /v1/ecg/watch and GET /v1/watch/model: shapes, every input kind, errors per file, and the limits."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from cardiosense_ml.watch.synthetic import apple_csv, strip

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml" / "tests"))
from test_watch_readers import _page, _pdf  # noqa: E402  (the synthetic watch PDF writer)

client = TestClient(app)


def _csv(**kw):
    meta = {k: kw.pop(k) for k in ("classification", "date", "version") if k in kw}
    return apple_csv(strip(fs=512, seconds=30, **kw)[0], **meta).encode()


def _export(entries: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("apple_health_export/export.xml", "<HealthData/>")
        for k, v in entries.items():
            zf.writestr(f"apple_health_export/electrocardiograms/{k}", v)
    return buf.getvalue()


def test_apple_export_zip_shapes():
    z = _export({"ecg_2026-12-02.csv": _csv(hr=165, classification="Inconclusive", date="2026-12-02 09:00:00 +0530"),
                 "ecg_2026-12-01.csv": _csv(hr=70, date="2026-12-01 09:00:00 +0530"),
                 "ecg_bad.csv": b"nothing here"})
    r = client.post("/v1/ecg/watch", files=[("files", ("export.zip", z))])
    assert r.status_code == 200, r.text
    body = r.json()
    json.dumps(body)
    assert body["summary"] == {"strips": 2, "needing_explanation": 1, "explained": 1, "files_with_errors": 1}
    assert body["errors"][0]["file"] == "export.zip/ecg_bad.csv"
    first, second = body["strips"]
    assert first["recorded"].startswith("2026-12-01") and second["recorded"].startswith("2026-12-02")
    for s in body["strips"]:
        assert {"file", "vendor", "recorded", "watch", "seconds", "beats", "rate", "irregularity", "noise",
                "explanation", "rhythm", "display", "notes"} <= set(s)
        assert s["display"]["fs"] == 125 and s["display"]["units"] == "mV" and len(s["display"]["signal"]) > 3700
        assert s["beats"]["list"] and {"t", "class"} <= set(s["beats"]["list"][0])
        assert s["noise"]["segments"] and s["vendor"] == "apple"
    assert first["watch"] == {"label": "Sinus Rhythm", "kind": "sinus", "classified": True, "software_version": "2",
                              "device": "Watch7,1"}
    assert not first["explanation"]["applies"]
    ex = second["explanation"]
    assert ex["applies"] and ex["rule"] == "rate_high" and ("165" in ex["reason"] or "164" in ex["reason"])
    assert ex["source"].startswith("https://support.apple.com")
    assert 150 < second["rate"]["average_bpm"] < 180
    assert body["intended_use"].startswith("Research demonstration")
    assert "Jane" not in r.text and "Jan 1, 1980" not in r.text  # personal fields never leave the reader


def test_rhythm_reading_is_the_lead_i_model():
    r = client.post("/v1/ecg/watch", files=[("files", ("ecg.csv", _csv(hr=72)))])
    body = r.json()
    rh = body["strips"][0]["rhythm"]
    if body["models"]["rhythm"] is None:
        pytest.skip("partial bundle not present")
    assert rh["leads"]["scenario"] == "lead1" and abs(rh["leads"]["test_macro_auc"] - 0.847) < 0.001
    assert any(s["code"] == "AFIB" for s in rh["statements"]) and len(rh["afib_by_10s_window"]) == 3
    assert abs(body["models"]["rhythm"]["lead_i_test_macro_auc"] - 0.847) < 0.001


def test_loose_csvs_and_pdfs_together():
    x = strip(fs=512, seconds=30, hr=70)[0]
    files = [("files", ("a.csv", _csv(hr=60, date="2026-12-05 09:00:00 +0530"))),
             ("files", ("b.pdf", _pdf(_page(x)))),
             ("files", ("c.pdf", _pdf(b"q 10 0 0 10 0 0 cm /Im1 Do Q"))),
             ("files", ("a.csv", _csv(hr=65, date="2026-12-04 09:00:00 +0530")))]  # same name twice: both kept
    r = client.post("/v1/ecg/watch", files=files)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["summary"]["strips"] == 3
    assert {s["source"] for s in b["strips"]} == {"csv", "pdf-vector"}
    assert b["errors"] == [{"file": "c.pdf", "error": b["errors"][0]["error"]}]
    assert b["errors"][0]["error"].startswith("Not supported yet")
    assert {s["file"] for s in b["strips"]} == {"a.csv", "a (2).csv", "b.pdf"}


def test_nothing_readable_is_422_with_each_problem():
    r = client.post("/v1/ecg/watch", files=[("files", ("x.jpg", b"\xff\xd8\xff")), ("files", ("y.csv", b"1\n2\n"))])
    assert r.status_code == 422
    e = r.json()
    assert "No watch ECG" in e["error"] and len(e["problems"]) == 2 and e["problems"][0].startswith("x.jpg: ")
    assert client.post("/v1/ecg/watch").status_code == 422


def test_limits():
    r = client.post("/v1/ecg/watch", files=[("files", ("big.zip", b"0" * (26 * 1024 * 1024)))])
    assert r.status_code == 413
    r = client.post("/v1/ecg/watch", files=[("files", (f"{i}.csv", b"1")) for i in range(201)])
    assert r.status_code == 422 and "Too many files" in r.json()["error"]


def test_rate_limit_applies_to_the_watch_endpoint(monkeypatch):
    import api.main as m

    monkeypatch.setenv("CARDIOSENSE_RATE_PER_MINUTE", "2")
    c = TestClient(m.create_app())
    codes = [c.post("/v1/ecg/watch", files=[("files", ("y.csv", b"1\n"))]).status_code for _ in range(3)]
    assert codes == [422, 422, 429]


def test_watch_model_card():
    r = client.get("/v1/watch/model")
    assert r.status_code == 200
    b = r.json()
    assert b["rules"]["sources"]["apple"]["url"].startswith("https://support.apple.com")
    assert b["rules"]["extra_beats_inconclusive"] == 4 and "Dash" in b["rules"]["explained"]
    if b["beats"] is not None:
        assert b["beats"]["classes"] == ["N", "S", "V"] and "mitbih_ds2_mlii" in b["beats"]["test"]


def test_without_the_beat_model(monkeypatch, tmp_path):
    import api.main as m

    monkeypatch.setattr(m, "BEAT_MODEL_DIR", tmp_path)
    m.watch_models.cache_clear()
    try:
        r = client.post("/v1/ecg/watch", files=[("files", ("ecg.csv", _csv(hr=70)))])
        assert r.status_code == 200
        s = r.json()["strips"][0]
        assert s["beats"]["classifier"] is None and any("not loaded" in n for n in s["notes"])
        assert r.json()["models"]["beats"] is None
    finally:
        m.watch_models.cache_clear()
