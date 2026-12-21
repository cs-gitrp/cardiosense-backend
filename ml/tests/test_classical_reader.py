"""The shipped classical reader (git LFS): parity with LightGBM, reasons that add up, refusals, and the council field."""
from __future__ import annotations

import json
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml import criteria
from cardiosense_ml.classical import council as C
from cardiosense_ml.classical import features as F
from cardiosense_ml.classical.reader import ClassicalReader

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "registry" / "classical-ptbxl-v1"
_f = BUNDLE / "model.onnx"
pytestmark = pytest.mark.skipif(not _f.exists() or _f.read_bytes()[:40].startswith(b"version https://git-lfs"),
                                reason="classical reader not checked out (git LFS)")


@lru_cache(maxsize=1)
def reader():
    return ClassicalReader(BUNDLE)


def demo(name):
    from cardiosense_ml.io.readers import read_ecg

    h = ROOT / "samples" / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


def test_the_served_files_compute_what_lightgbm_computed():
    z = np.load(BUNDLE / "parity.npz")
    r = reader()
    for x, raw, contrib in zip(z["x"], z["raw"], z["contrib"]):
        got, p = r.predict(x)
        assert got == pytest.approx(raw, abs=1e-4)
        assert p == pytest.approx(1 / (1 + np.exp(-(raw * r.slope + r.offset))), abs=1e-4)
        phi = r.explainer(x)
        assert np.abs(phi - contrib[:, :-1]).max() < 1e-4
        assert phi.sum(axis=1) + r.explainer.bias == pytest.approx(got, abs=1e-4)


def test_reasons_add_up_to_the_probability_shown():
    r = reader()
    got = r(demo("ptbxl00172_crbbb"))
    for code in r.codes:
        k = r.codes.index(code)
        z = r.contributions(got["x"], code).sum() + r.explainer.bias[k] * r.slope[k] + r.offset[k]
        assert 1 / (1 + np.exp(-z)) == pytest.approx(got["calls"][code]["probability"], abs=1e-5)


@pytest.mark.parametrize("name,code,sign", [
    ("ptbxl00172_crbbb", "CRBBB", "qrs_net_V1_mv"),   # right bundle block: an upright QRS in V1
    ("ptbxl00598_clbbb", "CLBBB", "qrs_ms"),          # left bundle block: a wide QRS
    ("ptbxl08215_afib", "AFIB", "p_waves_pct"),  # atrial fibrillation: no P waves
])
def test_the_reason_is_the_textbook_sign(name, code, sign):
    r = reader()
    got = r(demo(name))
    assert got["calls"][code]["call"] == "likely"
    why = r.reasons(got["x"], [code])[code]
    assert 1 <= len(why) <= 3 and why[0]["measurement"] == sign and why[0]["effect"] == "raised", why
    for w in why:
        assert w["text"].endswith(f"{w['effect']} it") and (w["contribution"] > 0) == (w["effect"] == "raised")


def test_never_unlikely_above_one_half(monkeypatch):
    r = reader()
    k = r.codes.index("NORM")
    fit = {**r.fit, "q_pos": list(r.fit["q_pos"])}
    fit["q_pos"][k] = 0.05  # as for a very common finding: "absent" allowed up to 0.95
    p = np.zeros(len(r.codes))
    p[k] = 0.7
    monkeypatch.setattr(r, "fit", fit)
    monkeypatch.setattr(r, "predict", lambda x: (p, p))
    assert r(demo("ptbxl00057_norm"))["calls"]["NORM"]["call"] == "can't tell"


def test_a_longer_recording_is_read_on_its_first_ten_seconds():
    from dataclasses import replace

    e, r = demo("ptbxl00172_crbbb"), reader()
    long = replace(e, signal=np.concatenate([e.signal, e.signal[:2500]]))
    assert r(long, {"ok": False, "reason": "of the whole recording"}, None)["calls"] == r(e)["calls"]


def test_it_declines_rather_than_guess():
    from dataclasses import replace

    e, r = demo("ptbxl00057_norm"), reader()
    assert r(replace(e, signal=np.zeros_like(e.signal)))["ok"] is False
    assert r(replace(e, signal=e.signal[::5], fs=100.0))["ok"] is False


@pytest.mark.parametrize("damage", ["model", "features", "failed"])
def test_a_wrong_bundle_is_not_loaded(tmp_path, damage):
    d = tmp_path / "b"
    shutil.copytree(BUNDLE, d)
    b = json.loads((d / "bundle.json").read_text())
    if damage == "model":
        (d / "model.onnx").write_bytes((d / "model.onnx").read_bytes()[:-1] + b"x")
    elif damage == "features":
        b["features"][0] = "something_else"
    else:
        b["ships"] = False
    (d / "bundle.json").write_text(json.dumps(b))
    with pytest.raises(RuntimeError):
        ClassicalReader(d)


def test_the_shipped_findings_passed_the_registered_rule():
    b = reader().bundle
    assert b["ships"] and b["test"]["macro"]["classical"]["shipped"]["macro_auc"] >= 0.80
    for s in b["statements"]:
        assert s["shown"] and s["training_positives"] >= 50 and s["calibration_positives"] >= 10
        assert s["calibration_auc"] >= 0.80 and s["auc"]["classical"]["auc"] >= 0.75
        assert s["test_positives"] < 10 or (s["missed"] <= 0.20 and s["wrong_likely"] <= 0.01)
    assert not set(b["not_shown"]) & set(reader().codes)


def _diagnosis(**calls):
    return {"status": "ok", "statements": [{"code": c, "name": c, "call": v, "probability": 0.5} for c, v in calls.items()]}


def test_the_council_field_says_who_said_what():
    r, e = reader(), demo("ptbxl00172_crbbb")
    mine = r(e)
    hidden = next(iter(r.bundle["not_shown"]))
    rules = {"statements": [{"code": "CRBBB", "rules": ["complete_rbbb"], "rules_verdict": "met"}]}
    out = C.read(r, mine, rules, _diagnosis(CRBBB="likely", NORM="likely", AFIB="can't tell", **{hidden: "likely", "TRIGU": "unlikely"}))
    f = {x["code"]: x for x in out["findings"]}
    assert out["available"] and f["CRBBB"]["agreement"] == "agree" and f["CRBBB"]["votes"]["yes"] == 3
    assert f["CRBBB"]["classical"]["reasons"] and f["CRBBB"]["rules"]["call"] == "likely"
    assert f["NORM"]["agreement"] == "disagree" and "NORM" in out["summary"]["disagree"] and f["NORM"]["classical"]["reasons"]
    for c in (hidden, "TRIGU"):
        assert f[c]["agreement"] is None and f[c]["classical"]["call"] is None and f[c]["classical"]["reason"]
    assert f["NORM"]["rules"]["verdict"] is None and f["NORM"]["rules"]["reason"]
    for x in f.values():
        if x["meaning"]:
            assert 0 <= x["meaning"]["ci95"][0] <= x["meaning"]["model_right"] <= x["meaning"]["ci95"][1] <= 1 and x["meaning"]["calls"] >= 10
    no = C.read(r, {"ok": False, "reason": "no reliable heartbeats found"}, rules, _diagnosis(CRBBB="likely"))
    assert no["available"] is False and "heartbeats" in no["reason"] and no["findings"] == []


def test_criteria_verdicts_and_votes_are_not_mixed_up():
    met, rows = {"met_counts": True, "not_met_counts": False}, {"rules": ["q"], "code": "IMI"}
    part = lambda v, c=met: C._rules_part({**rows, "rules_verdict": v}, c)
    assert part(criteria.MET)["call"] == "likely" and part(criteria.NOT_MET)["call"] is None
    assert "misses" in part(criteria.NOT_MET)["reason"] and "could not" in part(criteria.NA)["reason"]
    assert part(criteria.MET, None)["call"] is None and len(F.NAMES) == 293
