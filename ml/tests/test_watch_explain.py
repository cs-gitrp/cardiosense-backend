"""'Why inconclusive': every vendor rule fires on a strip built for it, the measures behave, and every inconclusive
strip of a synthetic Apple export gets a reason through the whole pipeline."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml import beats as B
from cardiosense_ml.watch import explain as X
from cardiosense_ml.watch.pipeline import analyse_files, analyse_strip
from cardiosense_ml.watch.readers import label_kind, parse_apple_csv
from cardiosense_ml.watch.synthetic import apple_csv, strip

REGISTRY = Path(__file__).parents[1] / "registry"
CLEAN = {"segments": [], "noisy_seconds": 0, "noisy_fraction": 0.0, "verdict": "clean"}


def _beats(hr, seconds=30.0, extra=(), kind="V", jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rr = 60 / hr
    t, labels, cur, i = [], [], 0.5, 0
    while cur < seconds - 0.3:
        t.append(cur)
        labels.append(kind if i in extra else "N")
        nxt = rr * (1 + jitter * rng.uniform(-1, 1))
        if i + 1 in extra:
            nxt = 0.6 * rr
        elif i in extra:
            nxt = 1.4 * rr
        cur += nxt
        i += 1
    return np.array(t), labels


def _why(vendor, label, hr, version="2", **kw):
    t, lab = _beats(hr, **{k: v for k, v in kw.items() if k in ("extra", "kind", "jitter", "seconds")})
    return X.explain(vendor, label, label_kind(label), version, kw.get("seconds", 30.0), t, lab,
                     kw.get("noise", CLEAN), kw.get("height", 1.0))


# ------------------------------------------------------------------------------------------------- each rule

@pytest.mark.parametrize("vendor,version,hr,rule", [
    ("apple", "2", 45, "rate_low"), ("apple", "2", 160, "rate_high"), ("apple", "1", 130, "rate_high"),
    ("apple", "1", 110, "rate_high"),                 # version 1: 100-120 bpm without AF is Inconclusive (Apple)
    ("apple", "2", 120, "rate_above_sinus_range"),    # version 2: sinus only 50-100 bpm
    ("fitbit", None, 125, "rate_high"), ("fitbit", None, 48, "rate_low"),
    ("samsung", None, 105, "rate_high"), ("withings", None, 105, "rate_high"), ("kardia", None, 104, "rate_high"),
    ("kardia", None, 46, "rate_low"),
])
def test_rate_rules_fire_per_vendor(vendor, version, hr, rule):
    label = "Unclassified" if vendor == "kardia" else "Inconclusive"
    w = _why(vendor, label, hr, version=version)
    assert w["applies"] and w["rule"] == rule, w["rules_fired"]
    assert f"{hr}" in w["reason"] or f"{hr - 1}" in w["reason"] or f"{hr + 1}" in w["reason"]
    assert w["source"] == X.SOURCES[vendor][0]


def test_rates_inside_range_do_not_fire():
    assert _why("fitbit", "Inconclusive", 110)["rule"] is None     # Fitbit: up to 120
    assert _why("apple", "Inconclusive", 80)["rule"] is None


def test_extra_beats_rule_and_its_source():
    w = _why("apple", "Inconclusive", 70, extra=(5, 12, 19, 26))
    assert w["rule"] == "extra_beats" and "4 early" in w["reason"] and "PVC" in w["reason"]
    assert w["source_kind"].startswith("user reports")
    w = _why("apple", "Inconclusive", 70, extra=(5, 12, 19, 26), kind="S")
    assert w["rule"] == "extra_beats" and "PAC" in w["reason"]
    w = _why("apple", "Inconclusive", 70, extra=(5,))
    assert w["rule"] == "few_extra_beats" and w["rules_fired"][0]["strength"] == "may explain"


def test_noise_rule_from_segments():
    x, _, _ = strip(fs=500, seconds=30, burst=(5, 20))
    noise = X.segment_noise(x, 500)
    assert noise["verdict"] != "clean" and noise["noisy_seconds"] >= 10
    assert len(noise["segments"]) == 6 and not noise["segments"][-1]["issues"]
    w = _why("apple", "Poor Recording", 70, noise=noise)
    assert w["rule"] == "noise" and "5-10 s" in w["reason"]
    clean = X.segment_noise(strip(fs=500, seconds=30)[0], 500)
    assert clean["verdict"] == "clean"


def test_no_beats_short_and_low_signal():
    w = X.explain("apple", "Inconclusive", "inconclusive", "2", 30, np.array([1.0]), ["N"], CLEAN, None)
    assert w["rule"] == "no_beats"
    w = _why("kardia", "Unclassified", 70, seconds=20)
    assert w["rule"] == "short"
    w = _why("apple", "Inconclusive", 70, height=0.08)
    assert w["rule"] == "low_signal"


def test_irregular_rhythm_without_extra_beats():
    w = _why("apple", "Inconclusive", 80, jitter=0.35)
    assert w["irregularity"]["verdict"].startswith("irregularly irregular")
    assert w["rule"] == "irregular"


def test_cannot_tell_and_classified_strips():
    w = _why("apple", "Inconclusive", 72)
    assert w["reason"] is None and "can't tell why" in w["summary"] and w["cannot_check"]
    w = _why("apple", "Sinus Rhythm", 72, extra=(5,))
    assert not w["applies"] and w["reason"] is None and "1 early beat" in w["summary"]


def test_rate_label_disagreement_is_said():
    w = _why("apple", "Heart Rate Over 150", 80)
    assert any(f["id"] == "rate_label_disagrees" for f in w["rules_fired"])


def test_measures():
    t, lab = _beats(60, extra=(3, 5, 7, 9))
    p = X.beat_patterns(lab)
    assert p["bigeminy"] and p["early_beats"] == 4 and p["counts"]["V"] == 4
    p = X.beat_patterns(["N", "V", "V", "N", "V", "V", "V", "N"])
    assert p["couplets"] == 1 and p["longest_run"] == 3
    irr = X.rr_irregularity(*_beats(60, extra=(3, 10, 17)))
    assert irr["verdict"] == "regular" and irr["left_out_near_extra_beats"] == 6
    r = X.rate_summary(np.arange(0, 30, 0.75))
    assert abs(r["average_bpm"] - 80) < 1e-6 and abs(r["min_bpm"] - 80) < 1e-6
    assert X.rate_summary(np.array([1.0]))["average_bpm"] is None


# ------------------------------------------------------------------------------------------------- pipeline

class RRStub:
    """Stands in for the beat bundle: a beat 25% early is called V (the real bundle is tested in test_beats.py)."""
    bundle = {"name": "rr-stub", "version": "0"}

    def classify(self, x, r):
        _, rr = B.beat_inputs(x, r)
        lab = ["V" if f[0] < 0.75 else "N" for f in rr]
        p = np.array([[0.1, 0.1, 0.8] if l == "V" else [0.8, 0.1, 0.1] for l in lab])
        return lab, p


def _zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for k, v in entries.items():
            zf.writestr(f"apple_health_export/electrocardiograms/{k}", v)
    return buf.getvalue()


def _test_export():
    """Inconclusive strips with four different causes, plus classified ones."""
    mk = lambda **kw: strip(fs=512, seconds=30, **kw)[0]
    return _zip({
        "ecg_2026-12-01.csv": apple_csv(mk(hr=70), date="2026-12-01 08:00:00 +0530"),
        "ecg_2026-12-02.csv": apple_csv(mk(hr=70, pvc=(5, 12, 19, 26, 33)), date="2026-12-02 08:00:00 +0530",
                                        classification="Inconclusive"),
        "ecg_2026-12-03.csv": apple_csv(mk(hr=110), date="2026-12-03 08:00:00 +0530", classification="Inconclusive",
                                        version="1"),
        "ecg_2026-12-04.csv": apple_csv(mk(hr=70, burst=(3, 25)), date="2026-12-04 08:00:00 +0530",
                                        classification="Poor Recording"),
        "ecg_2026-12-05.csv": apple_csv(mk(hr=44), date="2026-12-05 08:00:00 +0530",
                                        classification="Heart Rate Under 50"),
        "ecg_2026-12-06.csv": apple_csv(mk(hr=75, af=True, seed=3), date="2026-12-06 08:00:00 +0530",
                                        classification="Atrial Fibrillation"),
    })


def test_every_inconclusive_strip_in_a_test_export_gets_a_reason():
    res = analyse_files({"export.zip": _test_export()}, beat_model=RRStub())
    s = res["strips"]
    assert [x["recorded"][:10] for x in s] == [f"2026-12-0{i}" for i in range(1, 7)]
    assert res["summary"] == {"strips": 6, "needing_explanation": 4, "explained": 4, "files_with_errors": 0}
    rules = [x["explanation"]["rule"] for x in s]
    assert rules == [None, "extra_beats", "rate_high", "noise", "rate_low", None]
    assert s[1]["beats"]["counts"]["V"] == 5
    assert all(x["display"]["fs"] == 125 and abs(len(x["display"]["signal"]) - 3750) <= 2 for x in s)
    assert s[0]["rhythm"]["status"] == "unavailable"


def test_pipeline_with_the_lead_i_rhythm_model():
    partial = REGISTRY / "ptbxl71-partial-v1"
    if not (partial / "bundle.json").exists():
        pytest.skip("partial bundle not present")
    from cardiosense_ml.diagnose import Diagnoser

    d = Diagnoser(partial)
    s = parse_apple_csv(apple_csv(strip(fs=512, seconds=30, hr=75, af=True, seed=3)[0],
                                  classification="Atrial Fibrillation"))
    out = analyse_strip(s, RRStub(), d)
    rh = out["rhythm"]
    assert rh["status"] in ("ok", "caution") and rh["leads"]["scenario"] == "lead1"
    assert abs(rh["leads"]["test_macro_auc"] - 0.847) < 0.001
    codes = {x["code"] for x in rh["statements"]}
    assert {"AFIB", "SR"} <= codes and codes <= set(__import__("cardiosense_ml.watch.pipeline", fromlist=["x"]).RHYTHM_CODES)
    assert all(x["test_auc"] is not None for x in rh["statements"] if x["code"] == "AFIB")
    assert len(rh["afib_by_10s_window"]) == 3


@pytest.mark.skipif(not (REGISTRY / "beats-mitbih-v1" / "bundle.json").exists(), reason="beat bundle not built yet")
def test_real_beat_bundle_explains_the_test_export():
    clf = B.BeatClassifier(REGISTRY / "beats-mitbih-v1")
    res = analyse_files({"export.zip": _test_export()}, beat_model=clf)
    assert res["summary"]["explained"] == res["summary"]["needing_explanation"] == 4
    pvc = res["strips"][1]
    assert pvc["beats"]["counts"]["V"] + pvc["beats"]["counts"]["S"] >= 4
