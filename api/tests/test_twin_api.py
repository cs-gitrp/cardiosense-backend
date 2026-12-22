"""The "twin" field of a reading and GET /v1/twin/model, with the production bundles and the shipped library (skipped
where git LFS files are not checked out)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main, twin

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "ml" / "registry"


def _real(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(
    not all(_real(p) for p in (REG / "ptbxl71-combined-v1" / "ecgfounder.onnx", REG / "normal-twin-v1" / "library.npz",
                               REG / "ptbxl71-partial-v1" / "resnet1d_wang_masked_x2.onnx",
                               ROOT / "ml" / "results" / "evidence" / "map" / "projection.npz")),
    reason="production bundles or the twin library (git LFS) not checked out")

CACHES = (main.diagnoser, main.map_placer, main._sample_analysis)


@pytest.fixture(scope="module")
def client():
    """The API on the full-size model, the partial one, and the shipped library."""
    old = main.MODEL_DIR, main.EXTRA_MODEL_DIRS
    main.MODEL_DIR, main.EXTRA_MODEL_DIRS = REG / "ptbxl71-combined-v1", [REG / "ptbxl71-partial-v1"]
    for c in CACHES:
        c.cache_clear()
    yield TestClient(main.app)
    main.MODEL_DIR, main.EXTRA_MODEL_DIRS = old
    for c in CACHES:
        c.cache_clear()


@pytest.fixture(scope="module")
def demos(client):
    return {s["name"]: client.get(f"/v1/samples/{s['name']}/analyze").json() for s in client.get("/v1/samples").json()}


def _analyze_csv(client, sig):
    lines = ["I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"] + [",".join("" if not np.isfinite(v) else f"{v:.4f}" for v in r)
                                                             for r in sig]
    r = client.post("/v1/ecg/analyze", files=[("files", ("a.csv", "\n".join(lines).encode()))], data={"fs": "500"})
    assert r.status_code == 200, r.text
    return r.json()


def _signal(client, name):
    return np.array(client.get(f"/v1/samples/{name}").json()["display"]["signal"], float)


def test_every_demo_has_a_twin_or_a_reason(demos):
    for name, a in demos.items():
        t = a["twin"]
        assert t["version"] == 1 and "another person's real ECG" in t["note"], name
        json.dumps(t, allow_nan=False)
        if t["status"] == "unavailable":
            assert t["reason"]["code"] and t["reason"]["text"].endswith("."), name
            continue
        b = t["beat"]
        assert len(b["you"]) == len(b["twin"]) == len(b["leads"]) == 12
        assert all(len(x) == 280 for x in b["twin"]) and all(x is None or len(x) == 280 for x in b["you"])
        rate = t["match"]["heart_rate_bpm"]
        assert abs(rate["you"] - rate["twin"]) <= 15.1, name
        assert -30 <= t["match"]["axis_deg"]["twin"] <= 90
        assert [s["id"] for s in t["segments"]] == ["P", "QRS", "ST", "T"]
        assert t["attribution"]["licence"] == "CC BY 4.0"
        qrs = next(d for d in t["differences"] if d["feature"] == "qrs_ms")
        assert qrs["you"] == pytest.approx(a["measurements"]["qrs_ms"], abs=0.01)  # the reading's own number


def test_left_bundle_branch_block_points_at_the_qrs(demos):
    t = demos["ptbxl00598_clbbb"]["twin"]
    assert t["status"] == "ok" and {s["id"]: s["notable"] for s in t["segments"]}["QRS"]
    qrs = next(d for d in t["differences"] if d["feature"] == "qrs_ms")
    assert qrs["diff"] > 25 and "ms wider here" in qrs["text"]
    assert t["match"]["axis_deg"]["outside_usual_range"] and any("outside the usual" in n for n in t["notes"])


def test_an_unmarked_finding_still_shows_its_number_and_the_limit(demos):
    """The right bundle branch block demo is one of the 18% of bundle branch blocks the marks miss: its wider QRS is
    listed with both numbers, unmarked, next to how often marks miss."""
    t = demos["ptbxl00172_crbbb"]["twin"]
    qrs = next(d for d in t["differences"] if d["feature"] == "qrs_ms")
    assert t["status"] == "ok" and not qrs["notable"] and qrs["diff"] > 25 and qrs["usual"] > qrs["diff"]
    assert "No mark does not mean nothing is there" in t["limits"]


def test_a_normal_ecg_is_not_given_differences(demos):
    t = demos["ptbxl00057_norm"]["twin"]
    assert t["status"] == "reads_normal" and any("little to show" in n for n in t["notes"])
    assert not any(s["notable"] for s in t["segments"]) and not any(d["notable"] for d in t["differences"])


def test_no_p_comparison_in_fibrillation(demos):
    t = demos["ptbxl08215_afib"]["twin"]
    assert t["status"] == "ok" and not t["p_wave"]["compared"] and "fibrillation" in t["p_wave"]["reason"]
    assert not t["segments"][0]["compared"] and not any(d["segment"] == "P" for d in t["differences"])


def test_a_rhythm_that_is_only_suspected_is_not_named(client):
    """Over its cut-off but "can't tell": P waves are left out, and the answer does not name a rhythm the reading does
    not claim."""
    ecg = main._sample_ecg("ptbxl08215_afib")
    base, d = main.inspect(ecg), main.diagnoser()(ecg)
    d = {**d, "statements": [{**s, "call": "can't tell", "flagged": True} if s["code"] == "AFIB" else s
                             for s in d["statements"]]}
    t = twin.finish(ecg, base, d, [], main._place(ecg), main.MAP_BUNDLE)
    assert not t["p_wave"]["compared"] and "could not be sure" in t["p_wave"]["reason"]
    assert "fibrillation" not in json.dumps(t)


def test_a_recognised_pacemaker_has_no_p_comparison_and_a_note(client):
    """The paced demo's pacing is missed by the model (probability 0.01), so here the call is set by hand."""
    ecg = main._sample_ecg("ptbxl01717_pace")
    base, d = main.inspect(ecg), main.diagnoser()(ecg)
    d = {**d, "statements": [{**s, "call": "likely"} if s["code"] == "PACE" else s for s in d["statements"]]}
    t = twin.finish(ecg, base, d, [], main._place(ecg), main.MAP_BUNDLE)
    assert not t["p_wave"]["compared"] and "pacemaker" in t["p_wave"]["reason"]
    assert any("set off by a pacemaker" in n for n in t["notes"])


def test_partial_and_unreadable_recordings_say_why(client):
    sig = _signal(client, "ptbxl00057_norm")
    short = _analyze_csv(client, sig[:3000])
    assert short["twin"]["status"] == "unavailable" and short["twin"]["reason"]["code"] == "needs_full_12_leads"
    assert short["twin"]["beat"] is None and short["twin"]["segments"] == []
    flat = sig.copy()
    flat[:, :8] = 0.0
    bad = _analyze_csv(client, flat)
    assert bad["diagnosis"]["status"] == "refused" and bad["twin"]["reason"]["code"] == "refused"


def test_one_bad_lead_is_left_out_of_the_comparison(client):
    sig = _signal(client, "ptbxl00598_clbbb")
    sig[:, 10] = 0.0
    t = _analyze_csv(client, sig)["twin"]
    assert t["status"] in ("ok", "reads_normal") and t["beat"]["you"][10] is None
    assert any("V5" in n for n in t["notes"]) and not any(d["lead"] == "V5" for d in t["differences"])


def test_a_rate_nobody_normal_has(client):
    """The 12-lead beat replayed at 190 bpm: no library record is near, and the answer says so."""
    sig = _signal(client, "ptbxl00057_norm")
    r = 60 / 190
    one = sig[np.argmax(sig[500:1000, 1]) + 500 - 60:][: int(r * 500)]
    one = one - np.linspace(0, 1, len(one))[:, None] * (one[-1] - one[0])
    t = _analyze_csv(client, np.tile(one, (5000 // len(one) + 1, 1))[:5000])["twin"]
    assert t["status"] == "unavailable" and t["reason"]["code"] in ("no_close_rate", "not_measured", "refused")


def test_the_field_changes_nothing_else_and_never_fails_the_reading(client, demos, monkeypatch):
    from cardiosense_ml.twin import serve

    name = "ptbxl00598_clbbb"
    main._sample_analysis.cache_clear()

    def boom(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(serve, "twin_block", boom)
    r = client.get(f"/v1/samples/{name}/analyze")
    main._sample_analysis.cache_clear()
    assert r.status_code == 200 and r.json()["twin"] is None
    rest = lambda a: {k: v for k, v in a.items() if k != "twin"}
    assert rest(r.json()) == rest(demos[name])
    assert "_vector" not in r.json()["map"]


def test_without_a_library_the_field_is_null(client, monkeypatch, tmp_path):
    monkeypatch.setattr(twin, "TWIN_DIR", tmp_path)
    assert twin.library() is None
    assert client.get("/v1/twin/model").status_code == 503
    assert main.analyze(main._sample_ecg("ptbxl00057_norm"))["twin"] is None


def test_a_corrupted_library_is_refused(client, monkeypatch, tmp_path):
    src = REG / "normal-twin-v1"
    (tmp_path / "card.json").write_bytes((src / "card.json").read_bytes())
    (tmp_path / "library.npz").write_bytes((src / "library.npz").read_bytes()[:-1] + b"x")
    monkeypatch.setattr(twin, "TWIN_DIR", tmp_path)
    assert twin.library() is None


def test_photos_and_children_are_not_compared(client, monkeypatch):
    from dataclasses import replace

    ecg = main._sample_ecg("ptbxl00598_clbbb")
    for changed, code in ((replace(ecg, source="photo"), "photo"), (replace(ecg, age=9.0), "child")):
        t = main.analyze(changed)["twin"]
        assert t["status"] == "unavailable" and t["reason"]["code"] == code and t["reason"]["text"].endswith(".")


def test_what_the_marks_miss_and_unsure_twins_are_said(demos):
    """V2 and three of four V4 groups failed their pre-registered targets on fold 10: the answer carries both."""
    v = json.loads((ROOT / "ml" / "results" / "normal_twin.json").read_text())
    pct = {g: round(100 * r["share"]) for g, r in v["V4_segment"].items()}
    seen = set()
    for name, a in demos.items():
        t = a["twin"]
        if t["status"] == "unavailable":
            continue
        assert "No mark does not mean nothing is there" in t["limits"], name
        assert all(f"{n} of 100" in t["limits"] for n in pct.values()), name
        unsure = t["twin"]["model_reads_normal"] is False
        assert unsure == any("our own model was less sure" in n for n in t["notes"]), name
        seen.add(t["twin"]["model_reads_normal"])
    assert None not in seen


def test_the_card(client):
    c = client.get("/v1/twin/model").json()
    v = c["validation"]
    assert v["V2_twin_reads_normal"]["passes"] is False and v["V4_segment"]["LVH"]["passes"] is False  # failures shown
    assert c["licence"] == "CC BY 4.0" and c["library"]["folds"] == "1-8" and c["library"]["n"] > 1000
    assert c["calibration"]["max_distance"] > 0 and set(c["calibration"]["segment_max"]) == {"P", "QRS", "ST", "T"}


def test_the_library_holds_what_the_card_says():
    card = json.loads((REG / "normal-twin-v1" / "card.json").read_text())
    data = (REG / "normal-twin-v1" / "library.npz").read_bytes()
    assert len(data) == card["library"]["bytes"] < 25_000_000
    a = np.load(io.BytesIO(data))
    assert len(a["ecg_id"]) == card["library"]["n"] == len(set(a["ecg_id"].tolist()))
    ids = np.fromfile(ROOT / "ml" / "results" / "evidence" / "map" / "ecg_id_i32.bin", "<i4")
    fold = np.fromfile(ROOT / "ml" / "results" / "evidence" / "map" / "fold_u8.bin", np.uint8)
    assert (fold[np.isin(ids, a["ecg_id"])] <= 8).all()  # fold 9 calibrates and fold 10 reports: never in the library
