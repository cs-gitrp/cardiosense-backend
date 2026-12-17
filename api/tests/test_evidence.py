"""Evidence endpoints: subgroups, failure gallery, map meta. Fixture data (make_evidence_fixtures.py) by default;
the real results files, when built, are checked for the same shape."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as main

FIXTURES = Path(__file__).parent / "data" / "evidence"
REAL = Path(__file__).resolve().parents[2] / "ml" / "results" / "evidence"


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "EVIDENCE_DIR", FIXTURES)
    main._evidence.cache_clear()
    yield TestClient(main.app)
    main._evidence.cache_clear()


def _numbers_have_n(cell: dict) -> None:
    """No number without its n: every AUC / rate block carries n (and positives)."""
    assert "n" in cell and "positives" in cell
    if cell.get("at_cutoff"):
        assert {"n", "positives", "tp", "fp", "fn", "tn"} <= set(cell["at_cutoff"])


def check_subgroups(s: dict) -> None:
    assert s["statements"] and "all" in s["groups"]
    for st in s["statements"]:
        assert {"code", "name", "groups"} <= set(st)
        for g, cell in st["groups"].items():
            _numbers_have_n(cell)
            assert cell["n"] == s["groups"][g]["n"]
            assert isinstance(cell["too_few"], bool)
            if cell["auc"] is not None:
                lo, hi = cell["auc_ci95"]
                assert lo is None or lo <= cell["auc"] <= hi
    for g, m in s["macro"].items():
        assert {"n", "statements", "macro_auc", "ci95"} <= set(m)


def check_failures(entry: dict) -> None:
    assert {"code", "name", "n", "positives", "counts", "cases", "rates", "reason_counts"} <= set(entry)
    for kind, cases in entry["cases"].items():
        assert len(cases) <= entry["counts"][kind]
        for c in cases:
            assert {"ecg_id", "p", "cutoff", "call", "reason", "reasons", "labels", "quality"} <= set(c)
            assert c["reason"] == c["reasons"][0]


def check_map(m: dict) -> None:
    assert m["k"] >= 1 and m["n"] > 0 and m["dims"] > 0
    assert m["total_bytes"] == sum(f["bytes"] for f in m["files"].values())
    fam = m["familiarity"]
    assert len(fam["quantiles"]) == 101 and fam["n_calibration"] > 0
    for p in fam["power"].values():
        assert {"n_probe", "n_clean", "auc", "auc_ci95"} <= set(p)
    assert len(m["quantisation"]["scale"]) == m["dims"]


def test_subgroups_shape_and_filter(client):
    r = client.get("/v1/evidence/subgroups")
    assert r.status_code == 200
    check_subgroups(r.json())
    one = client.get("/v1/evidence/subgroups", params={"code": "1avb"}).json()
    assert [s["code"] for s in one["statements"]] == ["1AVB"] and "macro" in one
    assert client.get("/v1/evidence/subgroups", params={"code": "NOPE"}).json() == {"error": "No such finding."}


def test_failures_index_and_one_finding(client):
    idx = client.get("/v1/failures").json()
    assert {s["code"] for s in idx["statements"]} == {"1AVB", "ISC_", "NORM"}
    assert "cases" not in idx["statements"][0]
    r = client.get("/v1/failures/isc_")
    assert r.status_code == 200
    e = r.json()
    check_failures(e)
    assert e["code"] == "ISC_" and e["has_calls"] is False and e["reasons"]
    assert client.get("/v1/failures/NORM").json()["counts"]["false_alarms"] >= 0


@pytest.mark.parametrize("bad", ["XYZ", "..%2Fsecrets", "A" * 20, "1AVB;drop"])
def test_failures_unknown_finding_is_404_in_the_one_error_shape(client, bad):
    r = client.get(f"/v1/failures/{bad}")
    assert r.status_code == 404 and set(r.json()) == {"error"}  # a path that is not a code never reaches a file


def test_map_meta(client):
    r = client.get("/v1/map/meta")
    assert r.status_code == 200
    check_map(r.json())


def test_missing_evidence_is_503_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "EVIDENCE_DIR", tmp_path)
    main._evidence.cache_clear()
    c = TestClient(main.app)
    for path in ("/v1/evidence/subgroups", "/v1/failures", "/v1/failures/1AVB", "/v1/map/meta"):
        r = c.get(path)
        assert r.status_code == 503 and r.json() == {"error": "The evidence data is not available on this server."}
    main._evidence.cache_clear()


@pytest.mark.skipif(not (REAL / "subgroups.json").exists(), reason="evidence results not built")
def test_real_results_have_the_same_shape():
    check_subgroups(json.loads((REAL / "subgroups.json").read_text()))
    f = json.loads((REAL / "failures.json").read_text())
    for e in f["statements"].values():
        check_failures(e)
    if (REAL / "map" / "meta.json").exists():
        m = json.loads((REAL / "map" / "meta.json").read_text())
        check_map(m)
        assert m["total_bytes"] < 6_000_000
        for name, info in m["files"].items():
            assert (REAL / "map" / name).stat().st_size == info["bytes"]
