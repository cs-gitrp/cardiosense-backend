"""The production bundles (git LFS, large): load, route and read real demo ECGs. Skips when not checked out."""
from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "ml" / "registry"
NAMES = ["ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1", "ptbxl71-combined-wander-v1",
         "ptbxl71-light-wander-v1"]


def _real(path: Path) -> bool:
    return path.exists() and not path.read_bytes()[:40].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(not all(_real(REG / n / "bundle.json") for n in NAMES)
                                or not _real(REG / "ptbxl71-combined-v1" / "ecgfounder.onnx"),
                                reason="production bundles not checked out (git LFS)")


def _demo(name):
    from cardiosense_ml.io.readers import read_ecg

    h = ROOT / "ml" / "samples" / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


@pytest.fixture(scope="module")
def reg():
    from cardiosense_ml.diagnose import Registry

    return Registry([REG / n for n in NAMES])


def test_combined_reads_rhythm_and_conduction(reg):
    af = reg(_demo("ptbxl08215_afib"))
    assert af["model"]["name"] == "ptbxl71-combined" and af["statements"][0]["code"] == "AFIB"
    rbbb = {s["code"]: s for s in reg(_demo("ptbxl00172_crbbb"))["statements"]}
    assert rbbb["CRBBB"]["call"] == "likely" and rbbb["CRBBB"]["probability"] > 0.8
    norm = reg(_demo("ptbxl00057_norm"))
    assert norm["statements"][0]["code"] in ("NORM", "SR")


def test_routing_by_what_each_bundle_can_read(reg):
    e = _demo("ptbxl00057_norm")
    assert reg(replace(e, signal=e.signal[:3000]))["model"]["name"] == "ptbxl71-light"  # 6 s
    limb = replace(e, signal=np.where(np.arange(12) < 6, e.signal, np.nan).astype(np.float32))
    r = reg(limb)
    assert r["model"]["name"] == "ptbxl71-partial" and r["leads"]["scenario"] == "limb6"
    assert r["leads"]["test_macro_auc"] == pytest.approx(0.881, abs=0.01)


def test_baseline_wander_goes_to_the_wander_trained_bundles(reg):
    from cardiosense_ml.quality_calibrate import damage

    e = _demo("ptbxl00057_norm")  # 0.27 mV of wander: below the 0.40 mV threshold
    assert reg(e)["model"]["name"] == "ptbxl71-combined" and reg(e)["routing"] is None
    wandering = replace(e, signal=damage(e.signal, "wander_mV", 2.0, np.random.default_rng(0)).astype(np.float32))
    r = reg(wandering)
    assert r["model"]["name"] == "ptbxl71-combined-wander"
    assert r["routing"]["from"] == "ptbxl71-combined" and r["routing"]["value"] > r["routing"]["above"] == 0.3974
    assert any("trained with baseline wander" in n for n in r["notes"])
    crbbb = reg(_demo("ptbxl00172_crbbb"))  # 0.46 mV, real: routed, and routing alone is not a caution
    assert crbbb["model"]["name"] == "ptbxl71-combined-wander" and crbbb["status"] == "ok"
    short = reg(replace(wandering, signal=wandering.signal[:3000]))  # 6 s: the light model's, then its wander twin
    assert short["model"]["name"] == "ptbxl71-light-wander" and short["routing"]["from"] == "ptbxl71-light"


GOLDEN = Path(__file__).parent / "data" / "served_golden.json"


def _served(reg) -> dict:
    """Every demo ECG through the combined bundle, plus one through light (6 s) and one through partial (limb leads)."""
    import json

    names = [s["name"] for s in json.loads((ROOT / "ml" / "samples" / "index.json").read_text())]
    cases = {n: _demo(n) for n in names}
    e = cases["ptbxl00057_norm"]
    cases["light:ptbxl00057_norm"] = replace(e, signal=e.signal[:3000])
    cases["partial:ptbxl00057_norm"] = replace(e, signal=np.where(np.arange(12) < 6, e.signal, np.nan).astype(np.float32))
    out = {}
    for k, ecg in cases.items():
        r = reg(ecg)
        out[k] = {"model": r["model"]["name"], "status": r["status"], "routed": r.get("routing") is not None,
                  "p": {s["code"]: s["probability"] for s in r.get("statements", [])},
                  "call": {s["code"]: s["call"] for s in r.get("statements", [])},
                  "criteria": _criteria(ecg, r), "map": _map(ecg, r),
                  "heart_age": _heart_age(ecg, r) if AGE_READY else None,
                  "council": _council(ecg, r) if COUNCIL_READY else None,
                  "twin": _twin(ecg, r) if TWIN_READY else None}
    return out


TWIN_LIBRARY = REG / "normal-twin-v1"
TWIN_READY = _real(TWIN_LIBRARY / "card.json") and _real(TWIN_LIBRARY / "library.npz")
needs_twin = pytest.mark.skipif(not TWIN_READY, reason="normal twin library not checked out (git LFS)")


@lru_cache(maxsize=1)
def _twin_library():
    from cardiosense_ml.twin.library import Library

    return Library(TWIN_LIBRARY, _placer().ecg_id, _placer().z_lay)


def _twin(ecg, diagnosis) -> dict | None:
    """The normal twin by the API's own block (cardiosense_ml.twin.serve), reduced to who it is and what is marked."""
    from api.main import MAP_BUNDLE, inspect
    from cardiosense_ml import criteria
    from cardiosense_ml.measured_findings import findings
    from cardiosense_ml.twin import serve

    if diagnosis["status"] == "refused" or not diagnosis["model"]["name"].startswith(MAP_BUNDLE):
        return None
    base, p = inspect(ecg), _placer()
    z = p(ecg)["_vector"].astype(np.float32) * p.scale + p.offset
    t = serve.twin_block(_twin_library(), z, *criteria.measurement_signal(ecg), base["measurements"], base["quality"],
                         diagnosis, findings(base["measurements"], ecg.sex), ecg.sex, ecg.age)
    return {"status": t["status"], "reason": (t["reason"] or {}).get("code"), "twin": (t["twin"] or {}).get("ecg_id"),
            "marked": {s["id"]: s["leads"] for s in t["segments"] if s["notable"]},
            "p_compared": (t["p_wave"] or {}).get("compared")}


CLASSICAL = REG / "classical-ptbxl-v1"
COUNCIL_READY = _real(CLASSICAL / "bundle.json") and _real(CLASSICAL / "model.onnx") and _real(CLASSICAL / "trees.npz")
needs_council = pytest.mark.skipif(not COUNCIL_READY, reason="classical reader not checked out (git LFS)")


def _council(ecg, diagnosis) -> dict | None:
    """The council by the API's own code (api.council), reduced to what each reader said."""
    from api import council
    from api.main import MAP_BUNDLE, inspect, reading_criteria

    base = inspect(ecg)
    full = diagnosis["model"]["name"].startswith(MAP_BUNDLE)
    c = council.finish(council.start(ecg, base, full), diagnosis, reading_criteria(ecg, base, diagnosis), MAP_BUNDLE)
    if not c["available"]:
        return None
    return {"classical": {f["code"]: [f["classical"]["call"], round(f["classical"]["probability"], 4)]
                          for f in c["findings"] if f["classical"]["call"]},
            "agreement": {f["code"]: f["agreement"] for f in c["findings"]},
            "reasons": {f["code"]: [w["measurement"] for w in f["classical"]["reasons"]]
                        for f in c["findings"] if f["classical"]["reasons"]}}


HEART_AGE = REG / "heart-age-v1"
# heart age ships only if it passed its pre-registered checks: without it every other production test still runs
AGE_READY = _real(HEART_AGE / "bundle.json") and _real(HEART_AGE / "heart_age.onnx")
needs_age = pytest.mark.skipif(not AGE_READY, reason="heart-age bundle not in ml/registry (or a git LFS pointer)")


@lru_cache(maxsize=1)
def _age_model():
    from cardiosense_ml.heart_age import HeartAge

    return HeartAge(HEART_AGE)


def _heart_age(ecg, diagnosis) -> dict | None:
    """Heart age by the API's rule (api.main.reading_heart_age): full 12-lead combined readings only."""
    from api.main import MAP_BUNDLE

    if diagnosis["status"] == "refused" or not diagnosis["model"]["name"].startswith(MAP_BUNDLE):
        return None
    from cardiosense_ml.heart_age import founder_input

    r = _age_model()(ecg)
    return {"estimate_years": r["estimate_years"], "interval_90": r["interval_90"],
            "quantiles": [round(float(v), 3) for v in _age_model().quantiles(founder_input(ecg))]}


@lru_cache(maxsize=1)
def _placer():
    from api.main import map_placer_for

    return map_placer_for(REG / "ptbxl71-combined-v1")


def _map(ecg, diagnosis) -> dict | None:
    """Where the ECG lands on the model's map, by the API's rule (api.main.reading_map): full 12-lead readings of the
    combined bundle or its wander twin only."""
    from api.main import MAP_BUNDLE

    if diagnosis["status"] == "refused" or not diagnosis["model"]["name"].startswith(MAP_BUNDLE):
        return None
    m = _placer()(ecg)
    return {"neighbours": [n["ecg_id"] for n in m["neighbours"]], "percentile": m["familiarity"]["percentile"],
            "position": m["position"]}


def _criteria(ecg, diagnosis) -> dict:
    """The textbook criteria as the API computes them: each rule's status and each statement's agreement."""
    from cardiosense_ml import criteria
    from cardiosense_ml.delineation.measure_learned import measure_learned
    from cardiosense_ml.measure import quality

    sig, fs = criteria.measurement_signal(ecg)
    c = criteria.read(sig, fs, measure_learned(sig, int(fs)), quality(sig, int(fs)), ecg.sex, ecg.age, diagnosis)
    return {"rules": {r["rule"]: r["status"] for r in c["rules"]},
            "agreement": {s["code"]: s["agreement"] for s in c["statements"]}}


def test_served_outputs_match_the_golden_readings(reg):
    """Guards against a runtime that computes the models differently: onnxruntime 1.23.2 (what Python 3.10 gets)
    fuses ecgfounder.onnx wrongly unless graph optimisations are off (cardiosense_ml/ort_session.py), which moved
    probabilities by 0.016 and flipped calls. Golden file: written on the tested stack (Python 3.11, onnxruntime 1.32)
    by `python api/tests/test_production_bundles.py --write`."""
    import json

    want, got = json.loads(GOLDEN.read_text()), _served(reg)
    assert got.keys() == want.keys()
    for k in want:
        assert (got[k]["model"], got[k]["status"]) == (want[k]["model"], want[k]["status"]), k
        assert got[k]["call"] == want[k]["call"], k
        for code, p in want[k]["p"].items():
            assert got[k]["p"][code] == pytest.approx(p, abs=1e-5), (k, code)
        assert got[k]["criteria"] == want[k]["criteria"], k
        assert (got[k]["map"] is None) == (want[k]["map"] is None), k
        if want[k]["map"]:
            assert got[k]["map"]["neighbours"] == want[k]["map"]["neighbours"], k
            assert got[k]["map"]["percentile"] == pytest.approx(want[k]["map"]["percentile"], abs=0.05), k
            assert got[k]["map"]["position"] == pytest.approx(want[k]["map"]["position"], abs=1e-3), k
        if COUNCIL_READY:
            assert (got[k]["council"] is None) == (want[k]["council"] is None), k
            if want[k]["council"]:
                g, w = got[k]["council"], want[k]["council"]
                assert (g["agreement"], g["reasons"]) == (w["agreement"], w["reasons"]), k
                assert {c: v[0] for c, v in g["classical"].items()} == {c: v[0] for c, v in w["classical"].items()}, k
                for c, v in w["classical"].items():
                    assert g["classical"][c][1] == pytest.approx(v[1], abs=2e-4), (k, c)
        if TWIN_READY:
            assert got[k]["twin"] == want[k]["twin"], k
        if not AGE_READY:
            continue
        assert (got[k]["heart_age"] is None) == (want[k]["heart_age"] is None), k
        if want[k]["heart_age"]:
            g, w = got[k]["heart_age"], want[k]["heart_age"]
            assert (g["estimate_years"], g["interval_90"]) == (w["estimate_years"], w["interval_90"]), k
            assert g["quantiles"] == pytest.approx(w["quantiles"], abs=0.01), k


# SHA-256 of the golden file as it was before the criteria were added (commit 76bece5), every case without "criteria"
GOLDEN_BEFORE_CRITERIA = "b54c5ee3db4b06d333a46daa1ce4d65f80031d0e91183cf6698301b8e0f4b0b5"


# ... and before the map was added (commit bb38931), every case without "map"
GOLDEN_BEFORE_MAP = "c31751d4df768b528d4e50eb5c8d45c638aeb0d443b63cbeb1f1ff1576b1608d"


# ... and before heart age was added (commit 2331dba), every case without "heart_age"
GOLDEN_BEFORE_HEART_AGE = "934e3a1c7015f179d64d8c8398aee335d3f1bae6f28d88eb33b665ecb921dca1"


# ... and before the council was added (commit e909b25), every case without "council"
GOLDEN_BEFORE_COUNCIL = "eddcef61fb2775029b149cb05c3ba3073bdd9b5f3a5bf267b8d31b9df49d3421"


# ... and before the normal twin was added (commit 97ef1f7), every case without "twin"
GOLDEN_BEFORE_TWIN = "faa147695bbcb7021f64d9680f64b4e9f27b91d6a21de221a557acc8d5afc73a"


def test_golden_file_only_gained_the_criteria_the_map_heart_age_the_council_then_the_twin():
    """The golden file was updated only by adding "criteria", then "map", then "heart_age", then "council", then "twin":
    every field it had before is the same."""
    import hashlib
    import json

    want = json.loads(GOLDEN.read_text())

    def sha(drop):
        before = {k: {f: v for f, v in case.items() if f not in drop} for k, case in want.items()}
        return hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()

    assert sha({"criteria", "map", "heart_age", "council", "twin"}) == GOLDEN_BEFORE_CRITERIA
    assert sha({"map", "heart_age", "council", "twin"}) == GOLDEN_BEFORE_MAP
    assert sha({"heart_age", "council", "twin"}) == GOLDEN_BEFORE_HEART_AGE
    assert sha({"council", "twin"}) == GOLDEN_BEFORE_COUNCIL
    assert sha({"twin"}) == GOLDEN_BEFORE_TWIN
    fields = {"call", "model", "p", "routed", "status", "criteria", "map", "council", "twin"} | ({"heart_age"} if AGE_READY else set())
    assert all(set(case) == fields for case in want.values())


@needs_age
def test_demo_heart_age_cases():
    """Every demo (full 12-lead, combined bundle) has heart age, a range around its estimate; 6-s and limb-lead
    readings have none."""
    want = json.loads(GOLDEN.read_text())
    assert want["light:ptbxl00057_norm"]["heart_age"] is None and want["partial:ptbxl00057_norm"]["heart_age"] is None
    demos = [k for k in want if ":" not in k]
    for k in demos:
        h = want[k]["heart_age"]
        assert h["interval_90"][0] <= h["estimate_years"] <= h["interval_90"][1], k


@needs_council
def test_demo_council_cases():
    """Every demo (full 12-lead, combined bundle) has a council; 6-s and limb-lead readings have none."""
    want = json.loads(GOLDEN.read_text())
    assert want["light:ptbxl00057_norm"]["council"] is None and want["partial:ptbxl00057_norm"]["council"] is None
    assert all(want[k]["council"]["agreement"] for k in want if ":" not in k)
    assert want["ptbxl00172_crbbb"]["council"]["agreement"]["CRBBB"] == "agree"


@needs_twin
def test_demo_twin_cases():
    """Bundle branch block is marked in the QRS, a normal ECG nowhere, fibrillation is not compared in the P wave; 6-s
    and limb-lead readings have no twin."""
    want = json.loads(GOLDEN.read_text())
    assert want["light:ptbxl00057_norm"]["twin"] is None and want["partial:ptbxl00057_norm"]["twin"] is None
    assert "QRS" in want["ptbxl00598_clbbb"]["twin"]["marked"]
    assert want["ptbxl00057_norm"]["twin"]["status"] == "reads_normal" and not want["ptbxl00057_norm"]["twin"]["marked"]
    assert want["ptbxl08215_afib"]["twin"]["p_compared"] is False


def test_demo_map_cases():
    """Every demo (full 12-lead, combined bundle) has a map; the 6-s and limb-lead readings have none."""
    import json

    want = json.loads(GOLDEN.read_text())
    assert want["light:ptbxl00057_norm"]["map"] is None and want["partial:ptbxl00057_norm"]["map"] is None
    demos = [k for k in want if ":" not in k]
    assert demos and all(len(want[k]["map"]["neighbours"]) == 15 for k in demos)


def test_demo_criteria_textbook_cases():
    """The demo ECGs whose label is a textbook rule meet it (LVH and 1AVB do not: see FINDINGS, 17 Dec 2026)."""
    import json

    want = json.loads(GOLDEN.read_text())
    assert want["ptbxl00172_crbbb"]["criteria"]["rules"]["complete_rbbb"] == "met"
    assert want["ptbxl00598_clbbb"]["criteria"]["rules"]["complete_lbbb"] == "met"
    assert want["ptbxl00172_crbbb"]["criteria"]["agreement"]["CRBBB"] == "agree"



@pytest.fixture()
def served_api(reg, monkeypatch):
    """api.main serving the production registry (the API tests otherwise use the small pilot bundle)."""
    import api.main as m

    monkeypatch.setattr(m, "diagnoser", lambda: reg)
    m.map_placer.cache_clear()
    yield m
    m.map_placer.cache_clear()


def test_the_reading_gains_the_map_and_nothing_else(served_api, monkeypatch):
    m = served_api
    ecg = _demo("ptbxl08215_afib")
    with_map = m.analyze(ecg)
    mp = with_map["map"]
    assert mp["k"] == 15 and len(mp["neighbours"]) == 15 and len(mp["position"]) == 3
    want = json.loads(GOLDEN.read_text())["ptbxl08215_afib"]["map"]["neighbours"]
    assert [n["ecg_id"] for n in mp["neighbours"]] == want
    monkeypatch.setattr(m, "reading_map", lambda *a: None)
    without = m.analyze(ecg)
    assert {k: v for k, v in with_map.items() if k != "map"} == {k: v for k, v in without.items() if k != "map"}


def test_the_map_never_fails_the_reading(served_api, monkeypatch):
    from cardiosense_ml.evidence.place import MapPlacer

    def boom(*a, **k):
        raise RuntimeError("x")

    ecg = _demo("ptbxl00057_norm")
    good = served_api.analyze(ecg)
    monkeypatch.setattr(MapPlacer, "__call__", boom)
    r = served_api.analyze(ecg)
    assert r["map"] is None and r["diagnosis"] == good["diagnosis"] and r["criteria"] == good["criteria"]
    monkeypatch.setattr(served_api, "EVIDENCE_DIR", Path("does-not-exist"))
    served_api.map_placer.cache_clear()
    assert served_api.analyze(ecg)["map"] is None


def test_no_map_for_readings_of_other_bundles(served_api):
    e = _demo("ptbxl00057_norm")
    assert served_api.analyze(replace(e, signal=e.signal[:3000]))["map"] is None  # 6 s: the light model


@needs_age
def test_the_reading_gains_heart_age_and_nothing_else(served_api, monkeypatch):
    m = served_api
    monkeypatch.setattr(m, "heart_age_model", _age_model)
    ecg = _demo("ptbxl08215_afib")
    with_age = m.analyze(ecg)
    want = json.loads(GOLDEN.read_text())["ptbxl08215_afib"]["heart_age"]
    h = with_age["heart_age"]
    assert (h["estimate_years"], h["interval_90"]) == (want["estimate_years"], want["interval_90"])
    assert h["model"]["name"] == "heart-age" and 0.88 <= h["coverage_test"] <= 0.92 and h["note"]
    monkeypatch.setattr(m, "reading_heart_age", lambda *a: None)
    without = m.analyze(ecg)
    assert {k: v for k, v in with_age.items() if k != "heart_age"} == \
           {k: v for k, v in without.items() if k != "heart_age"}


@needs_age
def test_heart_age_is_null_for_light_and_partial_readings(served_api, monkeypatch):
    monkeypatch.setattr(served_api, "heart_age_model", _age_model)
    e = _demo("ptbxl00057_norm")
    assert served_api.analyze(replace(e, signal=e.signal[:3000]))["heart_age"] is None  # 6 s: the light model


@needs_council
def test_the_reading_gains_the_council_and_nothing_else(served_api, monkeypatch):
    m = served_api
    ecg = _demo("ptbxl00172_crbbb")
    with_it = m.analyze(ecg)
    c = with_it["council"]
    assert c["available"] and {f["code"] for f in c["findings"]} == {s["code"] for s in with_it["diagnosis"]["statements"]}
    call = {s["code"]: s["call"] for s in with_it["diagnosis"]["statements"]}
    assert all(f["model"]["call"] == call[f["code"]] for f in c["findings"])
    json.dumps(with_it, allow_nan=False)
    monkeypatch.setattr(m.council, "finish", lambda *a: None)
    without = m.analyze(ecg)
    assert {k: v for k, v in with_it.items() if k != "council"} == {k: v for k, v in without.items() if k != "council"}


@needs_council
def test_the_council_never_fails_the_reading(served_api, monkeypatch):
    from cardiosense_ml.classical.reader import ClassicalReader

    def boom(*a, **k):
        raise RuntimeError("x")

    ecg = _demo("ptbxl00057_norm")
    good = served_api.analyze(ecg)
    monkeypatch.setattr(ClassicalReader, "__call__", boom)
    r = served_api.analyze(ecg)
    assert r["council"]["available"] is False and r["council"]["reason"]
    assert r["diagnosis"] == good["diagnosis"] and r["criteria"] == good["criteria"]
    e6 = served_api.analyze(replace(ecg, signal=ecg.signal[:3000]))["council"]  # 6 s: the light model
    assert e6["available"] is False and "10 seconds" in e6["reason"]


def test_perturbed_demos_route_like_the_evaluations_said(reg):
    """Break it yourself, on the production registry: wander goes to the wander-trained twin, missing chest leads to
    the partial model, a limb swap raises the swap warning."""
    from cardiosense_ml.perturb import apply

    norm = _demo("ptbxl00057_norm")
    wander, _ = apply(norm, {"wander_mV": 2.0}, seed=0)
    assert reg(wander)["routing"] is not None
    chest, _ = apply(norm, {"leads_missing": ["V1", "V2", "V3", "V4", "V5", "V6"]})
    assert reg(chest)["model"]["name"] == "ptbxl71-partial"
    swapped, _ = apply(norm, {"swap": "LA-RA"})
    assert any(n.startswith("Lead I looks inverted") for n in reg(swapped)["notes"])


@pytest.mark.parametrize("kind", ["muse-xml", "philips-xml", "hl7-aecg", "dicom"])
def test_every_demo_reads_the_same_from_a_hospital_file(reg, kind):
    """Each demo ECG written as a hospital file and read back: same model, same top finding, probabilities within 0.01.
    A call may move by one step (likely / can't tell) only where the probability sits on its cut-off: ptbxl00057_norm's
    sinus rhythm does (0.9761), and the format's rounding is enough to tip it."""
    import sys

    sys.path.insert(0, str(ROOT / "ml" / "tests"))
    from hospital_files import WRITERS

    from cardiosense_ml.io.readers import read_ecg

    moved = []
    for s in json.loads((ROOT / "ml" / "samples" / "index.json").read_text()):
        ecg = _demo(s["name"])
        a, b = reg(ecg), reg(read_ecg({"upload": WRITERS[kind](ecg.signal)}))
        assert (a["model"]["name"], a["status"]) == (b["model"]["name"], b["status"]), s["name"]
        assert a["statements"][0]["code"] == b["statements"][0]["code"], s["name"]
        p, q = ({x["code"]: x for x in r["statements"]} for r in (a, b))
        assert max(abs(p[c]["probability"] - q[c]["probability"]) for c in p) < 0.01, s["name"]
        moved += [(s["name"], c, p[c]["call"], q[c]["call"]) for c in p if p[c]["call"] != q[c]["call"]]
    assert moved in ([], [("ptbxl00057_norm", "SR", "likely", "can't tell")])


if __name__ == "__main__":
    import json
    import sys

    sys.path[:0] = [str(ROOT / "ml"), str(ROOT)]
    if sys.argv[1:] == ["--write"]:
        from cardiosense_ml.diagnose import Registry

        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(_served(Registry([REG / n for n in NAMES])), indent=1, sort_keys=True) + "\n")
        print("wrote", GOLDEN)
    elif sys.argv[1:] == ["--criteria"]:  # refresh only "criteria", keeping every other field exactly as it is
        from cardiosense_ml.diagnose import Registry

        old, new = json.loads(GOLDEN.read_text()), _served(Registry([REG / n for n in NAMES]))
        assert old.keys() == new.keys()
        GOLDEN.write_text(json.dumps({k: {**old[k], "criteria": new[k]["criteria"]} for k in old}, indent=1,
                                     sort_keys=True) + "\n")
        print("updated criteria in", GOLDEN)
    elif sys.argv[1:] == ["--map"]:  # add only "map", keeping every other field exactly as it is
        from cardiosense_ml.diagnose import Registry

        old, new = json.loads(GOLDEN.read_text()), _served(Registry([REG / n for n in NAMES]))
        assert old.keys() == new.keys()
        GOLDEN.write_text(json.dumps({k: {**old[k], "map": new[k]["map"]} for k in old}, indent=1,
                                     sort_keys=True) + "\n")
        print("updated map in", GOLDEN)
    elif sys.argv[1:] == ["--heart-age"]:  # add only "heart_age", keeping every other field exactly as it is
        from cardiosense_ml.diagnose import Registry

        old, new = json.loads(GOLDEN.read_text()), _served(Registry([REG / n for n in NAMES]))
        assert old.keys() == new.keys()
        GOLDEN.write_text(json.dumps({k: {**old[k], "heart_age": new[k]["heart_age"]} for k in old}, indent=1,
                                     sort_keys=True) + "\n")
        print("updated heart_age in", GOLDEN)
    elif sys.argv[1:] == ["--twin"]:  # add only "twin", keeping every other field exactly as it is
        from cardiosense_ml.diagnose import Registry

        old, new = json.loads(GOLDEN.read_text()), _served(Registry([REG / n for n in NAMES]))
        assert old.keys() == new.keys()
        GOLDEN.write_text(json.dumps({k: {**old[k], "twin": new[k]["twin"]} for k in old}, indent=1,
                                     sort_keys=True) + "\n")
        print("updated twin in", GOLDEN)
    elif sys.argv[1:] == ["--council"]:  # add only "council", keeping every other field exactly as it is
        from cardiosense_ml.diagnose import Registry

        old, new = json.loads(GOLDEN.read_text()), _served(Registry([REG / n for n in NAMES]))
        assert old.keys() == new.keys()
        GOLDEN.write_text(json.dumps({k: {**old[k], "council": new[k]["council"]} for k in old}, indent=1,
                                     sort_keys=True) + "\n")
        print("updated council in", GOLDEN)
