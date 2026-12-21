"""API v2: real demo ECGs, every upload path, and the failures a person can hit."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import SAMPLES, app

client = TestClient(app)


def _sample_files(name="ptbxl00057_norm"):
    return [("files", (f"{name}.hea", (SAMPLES / f"{name}.hea").read_bytes())),
            ("files", (f"{name}.dat", (SAMPLES / f"{name}.dat").read_bytes()))]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_samples_list_and_get():
    r = client.get("/v1/samples")
    assert r.status_code == 200
    names = [s["name"] for s in r.json()]
    assert "ptbxl00057_norm" in names and len(names) >= 10
    s = client.get("/v1/samples/ptbxl00598_clbbb").json()
    assert s["display"]["fs"] == 500 and len(s["display"]["signal"]) == 5000 and len(s["display"]["signal"][0]) == 12
    assert s["quality"]["verdict"] in ("good", "usable")
    assert 120 <= s["measurements"]["qrs_ms"] <= 200  # left bundle branch block: wide QRS
    assert client.get("/v1/samples/nope").status_code == 404
    assert client.get("/v1/samples/..%2F..%2Fetc").status_code == 404


def test_inspect_wfdb_upload_matches_sample():
    r = client.post("/v1/ecg/inspect", files=_sample_files())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["source"] == "wfdb" and body["summary"]["leads_missing"] == []
    assert body["measurements"]["ok"] and 55 <= body["measurements"]["heart_rate_bpm"] <= 75
    json.dumps(body)  # strictly JSON (no NaN)
    assert body == client.get("/v1/samples/ptbxl00057_norm").json()


def test_inspect_csv_needs_rate_and_reports_assumptions():
    sig = np.array(client.get("/v1/samples/ptbxl00057_norm").json()["display"]["signal"], dtype=float)
    odd = "\n".join(",".join(f"{v:.3f}" for v in row) for row in sig[:4321])
    r = client.post("/v1/ecg/inspect", files=[("files", ("a.csv", odd.encode()))])
    assert r.status_code == 422 and "sampling rate" in r.json()["error"]
    r = client.post("/v1/ecg/inspect", files=[("files", ("a.csv", odd.encode()))], data={"fs": "500"})
    assert r.status_code == 200 and any("standard order" in n for n in r.json()["summary"]["notes"])


def test_single_lead_watch_upload():
    lead_i = np.array(client.get("/v1/samples/ptbxl00057_norm").json()["display"]["signal"], dtype=float)[:, 0]
    lines = ["Name,Someone", "Sample Rate,500 hertz", "Lead,Lead I", "Unit,µV", ""] + [f"{v * 1000:.1f}" for v in lead_i]
    r = client.post("/v1/ecg/inspect", files=[("files", ("ecg.csv", "\n".join(lines).encode()))])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["leads_present"] == ["I"] and body["measurements"]["qrs_axis_deg"] is None
    assert "Someone" not in r.text
    assert all(row[1] is None for row in body["display"]["signal"][:10])  # missing leads are null, not zero


def test_rejections():
    z = np.random.default_rng(0).normal(0, 1, (5000, 12))
    z = (z - z.mean(0)) / z.std(0)
    buf = io.BytesIO()
    np.save(buf, z)
    r = client.post("/v1/ecg/inspect", files=[("files", ("z.npy", buf.getvalue()))])
    assert r.status_code == 422 and "normalised" in r.json()["error"]
    r = client.post("/v1/ecg/inspect", files=[("files", ("x.txt", b"hello"))])
    assert r.status_code == 422
    r = client.post("/v1/ecg/inspect", files=_sample_files(), data={"fs": "-5"})
    assert r.status_code == 422
    big = b"0," * (13 * 1024 * 1024)
    r = client.post("/v1/ecg/inspect", files=[("files", ("big.csv", big))])
    assert r.status_code == 413
    r = client.post("/v1/ecg/inspect")
    assert r.status_code == 422


def test_responses_are_compressed():
    r = client.get("/v1/samples/ptbxl00057_norm", headers={"Accept-Encoding": "gzip"})
    assert r.headers.get("content-encoding") == "gzip"
    assert int(r.headers["content-length"]) < 200_000  # ~370 KB of numbers before compression


def test_model_card():
    r = client.get("/v1/model")
    assert r.status_code == 200
    m = r.json()
    assert m["task"] == "superdiagnostic" and "Not a medical device" in m["intended_use"]
    for s in m["statements"]:
        assert 0 < s["threshold"] < 1 and 0.85 < s["test"]["auc"] <= 1 and len(s["test"]["auc_ci95"]) == 2


def test_analyze_sample_and_upload_agree():
    a = client.get("/v1/samples/ptbxl00057_norm/analyze").json()
    d = a.pop("diagnosis")
    assert a.pop("intended_use").startswith("Research demonstration")
    assert isinstance(a.pop("measured_findings"), list)
    assert isinstance(a.pop("criteria")["rules"], list)
    assert a.pop("map") is None  # the pilot bundle has no map (test_production_bundles.py covers it)
    assert a.pop("twin") is None  # nor, without the map, a normal twin (test_twin_api.py)
    assert a.pop("heart_age") is None  # nor heart age (full 12-lead combined readings only; test_heart_age_api.py)
    assert a.pop("council")["available"] is False  # nor the council (test_council_api.py, test_production_bundles.py)
    assert a == client.get("/v1/samples/ptbxl00057_norm").json()  # analysis adds, never changes, the inspection
    assert d["status"] == "ok" and d["statements"][0]["code"] == "NORM" and d["statements"][0]["flagged"]
    assert client.get("/v1/samples/nope/analyze").status_code == 404
    r = client.post("/v1/ecg/analyze", files=_sample_files())
    assert r.status_code == 200 and r.json()["diagnosis"] == d
    json.dumps(r.json())


def test_analyze_declines_without_twelve_leads():
    lead_i = np.array(client.get("/v1/samples/ptbxl00057_norm").json()["display"]["signal"], dtype=float)[:, 0]
    csv = "I\n" + "\n".join(f"{v:.4f}" for v in lead_i)
    r = client.post("/v1/ecg/analyze", files=[("files", ("one.csv", csv.encode()))], data={"fs": "500"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diagnosis"]["status"] == "refused" and "needs all 12 leads" in body["diagnosis"]["reason"]
    assert body["measurements"]["ok"]  # the rest of the report still works


def test_without_a_model(monkeypatch, tmp_path):
    import api.main as m

    monkeypatch.setattr(m, "MODEL_DIR", tmp_path)
    m.diagnoser.cache_clear()
    try:
        assert client.get("/v1/model").status_code == 503
        r = client.post("/v1/ecg/analyze", files=_sample_files("ptbxl00172_crbbb"))
        assert r.status_code == 200 and r.json()["diagnosis"]["status"] == "unavailable"
    finally:
        m.diagnoser.cache_clear()


def test_lfs_pointer_instead_of_model_is_unavailable_not_500(monkeypatch, tmp_path):
    import shutil

    import api.main as m

    shutil.copy(m.MODEL_DIR / "bundle.json", tmp_path / "bundle.json")
    (tmp_path / "model.onnx").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 2263319\n")
    monkeypatch.setattr(m, "MODEL_DIR", tmp_path)
    m.diagnoser.cache_clear()
    try:
        assert client.get("/v1/model").status_code == 503
        r = client.get("/v1/samples/ptbxl00172_crbbb/analyze")
        assert r.status_code == 200 and r.json()["diagnosis"]["status"] == "unavailable"
    finally:
        m.diagnoser.cache_clear()
        m._sample_analysis.cache_clear()


def test_corrupted_upload_is_explained():
    sig = np.array(client.get("/v1/samples/ptbxl00057_norm").json()["display"]["signal"], dtype=float)
    sig[100:120, 7] = 1e39
    body = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6\n" + "\n".join(",".join(f"{v:.4g}" for v in row) for row in sig)
    r = client.post("/v1/ecg/analyze", files=[("files", ("c.csv", body.encode()))], data={"fs": "500", "units": "mV"})
    assert r.status_code == 422 and "corrupted" in r.json()["error"]


def test_clinical_form_predict_and_card():
    f = client.get("/v1/clinical/form").json()
    assert f["model_loaded"] and {r["form_field"] for r in f["fields"]} >= {"age", "sex", "chest_pain"}
    assert sum(r["used_by_model"] for r in f["fields"]) == 6
    r = client.post("/v1/clinical/predict", json={"age": 58, "sex": "male", "chest_pain": "asymptomatic",
                                                  "max_heart_rate": 125, "exercise_angina": "yes",
                                                  "st_depression": 1.8})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.5 < body["probability"] < 1 and body["top_factors"] and any("not a medical device" in w for w in body["warnings"])
    low = client.post("/v1/clinical/predict", json={"age": 35, "sex": "female", "chest_pain": "non-anginal pain",
                                                    "max_heart_rate": 175, "exercise_angina": "no",
                                                    "st_depression": 0}).json()
    assert low["probability"] < body["probability"]
    bad = client.post("/v1/clinical/predict", json={"age": 7, "sex": "x", "nonsense": 1})
    assert bad.status_code == 422 and len(bad.json()["problems"]) >= 3  # every problem listed, not just the first
    uci = client.post("/v1/clinical/predict?uci_codes=true", json={"age": 58, "sex": 1, "cp": 4, "thalach": 125,
                                                                    "exang": 1, "oldpeak": 1.8})
    assert uci.status_code == 200 and abs(uci.json()["probability"] - body["probability"]) < 1e-9
    card = client.get("/v1/clinical/model").json()
    assert "held" in card["model_card_markdown"].lower() and card["training_rows"] == 918
    assert client.post("/v1/clinical/predict", json=[1, 2]).status_code == 422


def test_one_error_shape_everywhere():
    assert set(client.get("/v1/samples/nope").json()) == {"error"}
    r = client.post("/v1/clinical/predict", json=[1, 2])
    assert r.status_code == 422 and r.json()["error"] and r.json()["problems"]
    r = client.post("/v1/ecg/inspect")  # no files at all
    assert r.status_code == 422 and "files" in " ".join(r.json()["problems"])


def test_clinical_asymptomatic_is_explained_and_huge_numbers_are_input_errors():
    r = client.post("/v1/clinical/predict", json={"age": 40, "sex": "male", "chest_pain": "asymptomatic",
                                                  "max_heart_rate": 175, "exercise_angina": "no", "st_depression": 0})
    w = " ".join(r.json()["warnings"])
    assert "referred for angiography without chest pain" in w and "not a screening tool" in w
    assert client.post("/v1/clinical/predict", json={"age": 40, "sex": "male", "chest_pain": "no chest pain"}).status_code == 422
    r = client.post("/v1/clinical/predict", json={"age": 10 ** 400, "sex": "male", "chest_pain": "typical angina"})
    assert r.status_code == 422 and any("far outside" in p for p in r.json()["problems"])
    few = client.post("/v1/clinical/predict", json={"age": 50, "sex": "male", "chest_pain": "typical angina"}).json()
    assert any("very rough" in x for x in few["warnings"])  # 3 of the 6 inputs used are missing


def test_models_list():
    r = client.get("/v1/models")
    assert r.status_code == 200 and r.json()[0]["role"] == "primary" and r.json()[0]["name"] == "superdiag-pilot"


def test_measurements_use_the_learned_wave_boundaries():
    m = client.get("/v1/samples/ptbxl00172_crbbb").json()["measurements"]
    assert m["delineation"]["mode"] == "hybrid" and m["delineation"]["source"]["qrs_ms"] == "learned"
    assert 120 <= m["qrs_ms"] <= 150  # GE 12SL measured 136 ms; the classical method alone said 216
    one = client.get("/v1/samples/ptbxl00057_norm").json()["measurements"]
    assert "reason" not in one["delineation"]


def test_warm_up_loads_models_and_reads_a_demo():
    from api.main import warm_up

    w = warm_up()
    assert w["models"] and w["clinical"] and w["demo_reading"]


def test_measured_findings_in_the_reading():
    r = client.get("/v1/samples/ptbxl00172_crbbb/analyze").json()
    codes = {f["code"] for f in r["measured_findings"]}
    assert "WIDEQRS" in codes  # RBBB: QRS 133 ms by the learned boundaries
    assert all(f["definition"] for f in r["measured_findings"])


def test_perturb_reads_a_damaged_demo_and_reports_the_damage():
    r = client.post("/v1/ecg/perturb", json={"sample": "ptbxl00057_norm", "damage": {"white_noise_mV": 1.0}, "seed": 3})
    assert r.status_code == 200
    j = r.json()
    assert j["perturbation"] == {"sample": "ptbxl00057_norm", "seed": 3, "damage": {"white_noise_mV": 1.0}}
    assert j["quality"]["verdict"] != "good"  # heavy noise must not pass the quality check as clean


def test_perturb_refuses_unknown_samples_and_bad_damage():
    assert client.post("/v1/ecg/perturb", json={"sample": "nope", "damage": {}}).status_code == 404
    r = client.post("/v1/ecg/perturb", json={"sample": "ptbxl00057_norm", "damage": {"wander_mV": 99}})
    assert r.status_code == 422 and "wander_mV" in r.json()["error"]


def test_criteria_in_the_reading():
    r = client.get("/v1/samples/ptbxl00172_crbbb/analyze").json()
    c = r["criteria"]
    rules = {x["rule"]: x for x in c["rules"]}
    assert rules["complete_rbbb"]["status"] == "met" and rules["complete_lbbb"]["status"] == "not_met"
    assert rules["complete_rbbb"]["values"]["qrs_ms"] == pytest.approx(r["measurements"]["qrs_ms"], abs=0.01)
    assert "AHA/ACCF/HRS 2009" in rules["complete_rbbb"]["source"] and rules["complete_rbbb"]["statements"] == ["CRBBB"]
    for x in c["rules"]:
        assert set(x) >= {"rule", "name", "status", "values", "source", "statements"}
        assert x["status"] in ("met", "not_met", "not_measurable")
        assert (x["status"] == "not_measurable") == ("reason" in x)
    st = {x["code"]: x for x in c["statements"]}
    assert st["CRBBB"]["rules_verdict"] == "met" and set(st["CRBBB"]) == {
        "code", "rules", "rules_verdict", "model_call", "model_probability", "model_calls_it", "agreement"}
    assert all(x["agreement"] in ("agree", "model_only", "rules_only", "not_measurable", None) for x in st.values())
    assert c["morphology"]["ok"] and c["morphology"]["qrs_boundaries"]["source"] == "learned"
    assert set(c["morphology"]["leads"]) == {"I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"}
    json.dumps(c)


def test_criteria_add_a_field_and_change_no_other(monkeypatch):
    """The reading with the criteria equals the reading without them, plus the one new key."""
    import api.main as m

    ecg = m._sample_ecg("ptbxl00598_clbbb")
    with_c = m.analyze(ecg)
    monkeypatch.setattr(m, "reading_criteria", lambda *a: None)
    without = m.analyze(ecg)
    assert set(with_c) - set(without.keys() - {"criteria"}) == {"criteria"}
    assert {k: v for k, v in with_c.items() if k != "criteria"} == {k: v for k, v in without.items() if k != "criteria"}
    assert set(with_c) == {"summary", "patient", "quality", "measurements", "display", "diagnosis", "measured_findings",
                           "intended_use", "criteria", "map", "twin", "heart_age", "council"}


def test_no_map_without_the_combined_bundle():
    """The map comes from the combined bundle's ECGFounder; the pilot bundle these tests serve has none."""
    assert client.get("/v1/samples/ptbxl00057_norm/analyze").json()["map"] is None


def test_criteria_never_fail_the_reading(monkeypatch):
    import cardiosense_ml.criteria as crit

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(crit, "read", boom)
    r = client.post("/v1/ecg/analyze", files=_sample_files())
    assert r.status_code == 200 and r.json()["criteria"]["rules"] == [] and not r.json()["criteria"]["morphology"]["ok"]
    assert r.json()["diagnosis"]["status"] == "ok"


def test_criteria_on_a_single_lead_are_not_measurable():
    lead_i = np.array(client.get("/v1/samples/ptbxl00057_norm").json()["display"]["signal"], dtype=float)[:, 0]
    csv = "I\n" + "\n".join(f"{v:.4f}" for v in lead_i)
    c = client.post("/v1/ecg/analyze", files=[("files", ("one.csv", csv.encode()))], data={"fs": "500"}).json()["criteria"]
    st = {x["rule"]: x["status"] for x in c["rules"]}
    for k in ("lvh_voltage", "q_waves_any", "st_elevation_any", "low_voltage_chest", "rvh"):
        assert st[k] == "not_measurable", k
    assert st["low_voltage_limb"] == "not_met"  # lead I alone (1 mV) already disproves it
    assert all(x["agreement"] in ("not_measurable", None, "agree", "rules_only", "model_only") for x in c["statements"])
