"""The production bundles (git LFS, large): load, route and read real demo ECGs. Skips when not checked out."""
from __future__ import annotations

from dataclasses import replace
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
                  "criteria": _criteria(ecg, r)}
    return out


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


# SHA-256 of the golden file as it was before the criteria were added (commit 76bece5), every case without "criteria"
GOLDEN_BEFORE_CRITERIA = "b54c5ee3db4b06d333a46daa1ce4d65f80031d0e91183cf6698301b8e0f4b0b5"


def test_golden_file_only_gained_the_criteria():
    """The golden file was updated only by adding "criteria": every field it had before is byte-for-byte the same."""
    import hashlib
    import json

    want = json.loads(GOLDEN.read_text())
    before = {k: {f: v for f, v in case.items() if f != "criteria"} for k, case in want.items()}
    assert hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest() == GOLDEN_BEFORE_CRITERIA
    assert all(set(case) == {"call", "model", "p", "routed", "status", "criteria"} for case in want.values())


def test_demo_criteria_textbook_cases():
    """The demo ECGs whose label is a textbook rule meet it (LVH and 1AVB do not: see FINDINGS, 17 Dec 2026)."""
    import json

    want = json.loads(GOLDEN.read_text())
    assert want["ptbxl00172_crbbb"]["criteria"]["rules"]["complete_rbbb"] == "met"
    assert want["ptbxl00598_clbbb"]["criteria"]["rules"]["complete_lbbb"] == "met"
    assert want["ptbxl00172_crbbb"]["criteria"]["agreement"]["CRBBB"] == "agree"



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
