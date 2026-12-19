"""Hospital formats through the API: what comes back, what never does, and the list of formats."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import SAMPLES, _sample_ecg, app

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml" / "tests"))
from hospital_files import SECRETS, WRITERS  # noqa: E402

client = TestClient(app)


def _post(path: str, name: str, data: bytes):
    return client.post(path, files=[("files", (name, data))])


@pytest.mark.parametrize("kind", WRITERS)
def test_a_hospital_file_gives_the_demo_ecgs_reading_and_nothing_personal(kind, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    demo = client.get("/v1/samples/ptbxl00598_clbbb/analyze").json()
    data = WRITERS[kind](_sample_ecg("ptbxl00598_clbbb").signal)
    r = _post("/v1/ecg/analyze", "Quixotezebra_PIDX73915.bin", data)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["source"] == kind and body["summary"]["leads_missing"] == []
    assert body["patient"] == {"age": 60, "sex": "f"}
    a, b = (np.array(j["display"]["signal"], float) for j in (demo, body))
    assert a.shape == b.shape and np.abs(a - b).max() <= 0.007
    p, q = ({s["code"]: s["probability"] for s in j["diagnosis"]["statements"]} for j in (demo, body))
    assert p.keys() == q.keys() and max(abs(p[k] - q[k]) for k in p) < 0.02
    assert abs(demo["measurements"]["heart_rate_bpm"] - body["measurements"]["heart_rate_bpm"]) < 1
    assert abs(demo["measurements"]["qrs_ms"] - body["measurements"]["qrs_ms"]) <= 6
    broken = [_post("/v1/ecg/inspect", "Quixotezebra.bin", data[: len(data) * k // 8]) for k in range(1, 8)]
    assert {x.status_code for x in broken} <= {200, 422} and all(x.json()["error"] for x in broken if x.status_code == 422)
    everything = r.text + "".join(x.text for x in broken) + caplog.text + "".join(capfd.readouterr())
    for s in SECRETS:
        assert s.lower() not in everything.lower(), s


def test_formats_endpoint_is_honest_about_what_was_checked():
    r = client.get("/v1/ecg/formats")
    assert r.status_code == 200
    body = r.json()
    by = {f["source"]: f for f in body["formats"]}
    assert set(WRITERS) <= set(by) and body["max_upload_mb"] == 25
    assert by["muse-xml"]["extensions"] == [".xml"] and by["dicom"]["extensions"] == [".dcm"]
    assert all(f["checked_on"]["detail"] and f["how"] for f in body["formats"])
    assert by["hl7-aecg"]["checked_on"]["kind"] == "standard_example"


def test_other_xml_is_refused_in_plain_words():
    r = _post("/v1/ecg/inspect", "a.xml", b"<?xml version='1.0'?><note>hi</note>")
    assert r.status_code == 422 and "GE MUSE XML, Philips ECG XML and HL7 aECG" in r.json()["error"]
    bomb = b'<!DOCTYPE a [<!ENTITY x "y">]><RestingECG>&x;</RestingECG>'
    r = _post("/v1/ecg/inspect", "a.xml", bomb)
    assert r.status_code == 422 and "entities" in r.json()["error"]


def test_the_old_formats_still_read_as_before():
    files = [("files", (f"ptbxl00057_norm{e}", (SAMPLES / f"ptbxl00057_norm{e}").read_bytes())) for e in (".hea", ".dat")]
    assert client.post("/v1/ecg/inspect", files=files).json() == client.get("/v1/samples/ptbxl00057_norm").json()
