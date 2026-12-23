"""Model bundles and the served diagnosis step."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml.diagnose import CALL_NAMES, MIN_VAL_POSITIVES, f1_threshold

ML = Path(__file__).resolve().parents[1]
PILOT = ML / "registry" / "superdiag-pilot-v0"


def _brute_f1_threshold(y, p):
    best, best_t = -1.0, None
    for t in sorted(set(p.tolist()), reverse=True):  # highest cut-off first, so ties keep the higher one
        flag = p >= t
        tp = (flag & y).sum()
        f1 = 2 * tp / (flag.sum() + y.sum())
        if f1 > best + 1e-12:
            best, best_t = f1, t
    return best_t


def test_f1_threshold_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    for trial in range(30):
        n = int(rng.integers(40, 300))
        y = rng.random(n) < rng.uniform(0.1, 0.6)
        if y.sum() < MIN_VAL_POSITIVES or y.all():
            continue
        p = np.clip(y * rng.uniform(0, 0.4) + rng.random(n) * 0.7, 0, 1)
        if trial % 2:
            p = np.round(p, 1)  # heavy ties
        assert f1_threshold(y, p) == pytest.approx(_brute_f1_threshold(y, p)), trial


def test_f1_threshold_needs_enough_positives():
    y = np.zeros(200, bool)
    y[: MIN_VAL_POSITIVES - 1] = True
    assert f1_threshold(y, np.linspace(0, 1, 200)) is None
    assert f1_threshold(np.ones(50, bool), np.linspace(0, 1, 50)) is None
    y[: MIN_VAL_POSITIVES] = True
    assert f1_threshold(y, np.r_[np.ones(MIN_VAL_POSITIVES), np.zeros(200 - MIN_VAL_POSITIVES)]) == 1.0


torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")


def _fake_run(tmp_path, seed, classes=("MI", "NORM", "STTC"), n_val=300, n_test=300):
    from cardiosense_ml.nn.models import build

    torch.manual_seed(seed)
    m = build("resnet1d_wang", len(classes)).eval()
    d = tmp_path / f"run{seed}"
    d.mkdir()
    rng = np.random.default_rng(seed)
    cfg = {"task": "superdiagnostic", "arch": "resnet1d_wang", "window": 250, "stride": 125}
    torch.save({"state_dict": m.state_dict(), "classes": list(classes), "mean": rng.normal(0, 0.1, 12).astype(np.float32),
                "std": rng.uniform(0.1, 0.3, 12).astype(np.float32), "config": cfg}, d / "model.pt")
    lab = np.random.default_rng(99)  # labels shared by all runs (same records)
    val_y, test_y = (lab.random((n_val, len(classes))) < 0.3), (lab.random((n_test, len(classes))) < 0.3)
    val_y[:, 2] = False
    val_y[:5, 2] = True  # too rare on validation for a cut-off
    np.savez(d / "predictions.npz", classes=np.array(classes), val_ids=np.arange(n_val), test_ids=np.arange(n_test),
             val_logits=(val_y * 2.0 + rng.normal(0, 1.2, val_y.shape)).astype(np.float32), val_y=val_y.astype(np.float32),
             test_logits=(test_y * 2.0 + rng.normal(0, 1.2, test_y.shape)).astype(np.float32),
             test_y=test_y.astype(np.float32))
    (d / "summary.json").write_text(json.dumps({"config": cfg}))
    return d


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    from cardiosense_ml.diagnose import make_bundle

    tmp = tmp_path_factory.mktemp("bundle")
    runs = [_fake_run(tmp, 0), _fake_run(tmp, 1)]
    x = np.random.default_rng(5).normal(0, 0.3, (3, 1000, 12)).astype(np.float32)
    b = make_bundle(runs, tmp / "out", name="t", version="0", names={"MI": "Myocardial infarction"}, parity_x=x,
                    n_boot=50)
    return tmp, runs, b


def test_make_bundle_choices_come_from_validation_only(bundle):
    from cardiosense_ml.evaluate import calibrators

    tmp, runs, b = bundle
    z = [np.load(r / "predictions.npz") for r in runs]
    val = np.mean([q["val_logits"] for q in z], 0)
    cal, params = calibrators(val, z[0]["val_y"])
    assert b["calibration"]["temperatures"] == pytest.approx(params["temperature_per_label"])
    vp = cal["temperature_per_label"](val)
    for j, s in enumerate(b["statements"]):
        assert s["threshold"] == (None if j == 2 else pytest.approx(f1_threshold(z[0]["val_y"][:, j], vp[:, j])))
    assert b["statements"][0]["name"] == "Myocardial infarction" and b["statements"][1]["name"] == "NORM"
    assert "sensitivity" not in b["statements"][2]["test"]  # no cut-off, so no operating point
    assert b["parity"]["max_abs_diff"] < 1e-5
    assert not (tmp / "out" / "model.json").exists()


def test_make_bundle_rejects_runs_on_different_records(tmp_path):
    from cardiosense_ml.diagnose import make_bundle

    a = _fake_run(tmp_path, 0)
    b = _fake_run(tmp_path, 1, n_val=299)
    with pytest.raises(ValueError, match="val_ids"):
        make_bundle([a, b], tmp_path / "o", name="t", version="0")


def _real(seconds=15, fs=500, seed=8):
    from test_io import realistic

    return realistic(fs=fs, seconds=seconds, seed=seed).astype(np.float64)


def _ecg(signal, fs=500.0, notes=None):
    from cardiosense_ml.io.ecg import ECG

    return ECG(signal=np.asarray(signal, np.float32), fs=fs, source="test", notes=list(notes or []))


def test_diagnoser_matches_the_evaluation_path(bundle):
    from cardiosense_ml import conformal
    from cardiosense_ml.diagnose import Diagnoser
    from cardiosense_ml.export import torch_reference

    tmp, runs, b = bundle
    d = Diagnoser(tmp / "out")
    sig = _real()  # 15 s: only the first 10 s are read
    r = d(_ecg(sig))
    assert r["status"] == "ok", r
    assert r["notes"] == ["The first 10 s of 15 s were analysed."] and r["quality"]["seconds"] == 10
    from cardiosense_ml.io.ecg import resample

    x100 = resample(_ecg(sig), 100)[:1000]
    ref = torch_reference(runs, x100[None].astype(np.float32), np.array(b["calibration"]["temperatures"]))[0]
    calls = conformal.spoken(ref, conformal.predict(ref[None], b["conformal"]["fits"]["0.1"])[0])
    got = {s["code"]: s for s in r["statements"]}
    for j, c in enumerate(("MI", "NORM", "STTC")):
        assert got[c]["probability"] == pytest.approx(float(ref[j]), abs=1e-5)
        t = b["statements"][j]["threshold"]
        assert got[c]["flagged"] == (t is not None and ref[j] >= t)
        assert got[c]["call"] == CALL_NAMES[int(calls[j])]
    assert not got["STTC"]["flagged"]  # no cut-off: never flagged
    probs = [s["probability"] for s in r["statements"]]
    assert probs == sorted(probs, reverse=True)
    json.dumps(b, allow_nan=False)  # the bundle is strict JSON (an infinite conformal q is stored as null)


def test_quality_is_judged_on_the_part_the_model_reads(bundle):
    from cardiosense_ml.diagnose import Diagnoser

    tmp, _, _ = bundle
    d = Diagnoser(tmp / "out")
    bad_start = _real(seconds=30)
    bad_start[:5000, 6:] = 0.0  # chest leads off for the first 10 s only
    r = d(_ecg(bad_start))
    assert r["status"] == "refused" and "quality" in r["reason"] and r["quality"]["verdict"] == "unreadable"
    bad_end = _real(seconds=30)
    bad_end[7500:, 6:] = 0.0  # problems after the analysed part do not matter
    assert d(_ecg(bad_end))["status"] == "ok"


def test_reader_guesses_and_noisy_leads_give_caution(bundle):
    from cardiosense_ml.diagnose import Diagnoser
    from cardiosense_ml.io.ecg import ECG

    tmp, _, _ = bundle
    d = Diagnoser(tmp / "out")
    r = d(_ecg(_real(10), notes=["The sampling rate was not stated; 5000 samples were taken as a 10-second "
                                 "recording at 500 Hz."]))
    assert r["status"] == "caution" and any("sampling rate was not stated" in n for n in r["notes"])
    noisy = _real(10)
    noisy[:, 7] += np.random.default_rng(0).normal(0, 0.5, 5000)  # one very noisy lead
    r = d(_ecg(noisy))
    assert r["status"] == "caution" and r["quality"]["verdict"] == "usable", r["quality"]
    low = _real(10, fs=100)  # at 100 Hz the noise check is limited, and the reading says so
    r = d(_ecg(low, fs=100.0))
    assert r["status"] == "caution" and r["quality"]["noise_check"] == "limited"
    assert any("100 Hz" in n for n in r["notes"])


def test_diagnoser_refuses_what_it_cannot_read(bundle):
    from cardiosense_ml.diagnose import Diagnoser

    tmp, _, _ = bundle
    d = Diagnoser(tmp / "out")
    sig = _real(10)
    gap = sig.copy()
    gap[:, 7] = np.nan
    r = d(_ecg(gap))
    assert r["status"] == "refused" and "V2 is not recorded" in r["reason"]
    gap[:, 8] = np.nan
    assert "V2, V3 are not recorded" in d(_ecg(gap))["reason"]
    holes = sig.copy()
    holes[2000:2100, 2] = np.nan  # a few invalid samples inside the analysed part
    r = d(_ecg(holes))
    assert r["status"] == "refused" and r["statements"] == []
    r = d(_ecg(sig[:1000]))  # 2 s, below the 2.5 s window
    assert r["status"] == "refused" and "2.5 s" in r["reason"]
    for r in (d(_ecg(gap)), d(_ecg(sig[:1000]))):
        json.dumps(r, allow_nan=False)


def test_diagnoser_refuses_a_tampered_model(bundle, tmp_path):
    import shutil

    from cardiosense_ml.diagnose import Diagnoser

    src, _, _ = bundle
    shutil.copytree(src / "out", tmp_path / "b")
    with open(tmp_path / "b" / "model.onnx", "ab") as f:
        f.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        Diagnoser(tmp_path / "b")


@pytest.mark.skipif(not (PILOT / "model.onnx").exists() or (PILOT / "model.onnx").stat().st_size < 10_000,
                    reason="pilot bundle not checked out (git LFS)")
def test_shipped_pilot_reads_the_demo_ecgs_sensibly():
    from cardiosense_ml.diagnose import Diagnoser
    from cardiosense_ml.io.readers import read_ecg

    d = Diagnoser(PILOT)
    assert [s["code"] for s in d.bundle["statements"]] == ["CD", "HYP", "MI", "NORM", "STTC"]
    expect = {"ptbxl00057_norm": "NORM", "ptbxl01391_imi": "MI", "ptbxl00172_crbbb": "CD", "ptbxl00598_clbbb": "CD"}
    for name, code in expect.items():
        hea = ML / "samples" / f"{name}.hea"
        ecg = read_ecg({hea.name: hea.read_bytes(), hea.with_suffix(".dat").name: hea.with_suffix(".dat").read_bytes()})
        r = d(ecg)
        flagged = {s["code"] for s in r["statements"] if s["flagged"]}
        assert r["status"] == "ok" and code in flagged, (name, r)
    assert "NORM" not in flagged  # a bundle branch block is not a normal ECG


def _masked_bundle(tmp, with_val=True):
    from cardiosense_ml.diagnose import make_bundle
    from cardiosense_ml.nn.models import build

    d = _fake_run(tmp, 7)
    ck = torch.load(d / "model.pt", weights_only=False)
    torch.manual_seed(7)
    ck["state_dict"] = build("resnet1d_wang", 3, c_in=24).state_dict()
    ck["config"]["masked"] = True
    torch.save(ck, d / "model.pt")
    z = dict(np.load(d / "predictions.npz"))
    rng = np.random.default_rng(1)
    for sc, noise in (("print3x4", 1.6), ("limb6", 2.0), ("lead1", 3.0)):  # fewer leads: worse separation
        z[f"test_logits_{sc}"] = (z["test_y"] * 2.0 + rng.normal(0, noise, z["test_y"].shape)).astype(np.float32)
        if with_val:
            z[f"val_logits_{sc}"] = (z["val_y"] * 2.0 + rng.normal(0, noise, z["val_y"].shape)).astype(np.float32)
    np.savez(d / "predictions.npz", **z)
    b = make_bundle([d], tmp / f"masked_out{int(with_val)}", name="m", version="0", n_boot=20)
    return tmp / f"masked_out{int(with_val)}", b


def test_registry_routes_partial_ecgs_to_the_lead_presence_aware_model(bundle, tmp_path):
    from cardiosense_ml.diagnose import Registry

    tmp, _, plain = bundle
    mdir, masked = _masked_bundle(tmp_path)
    assert masked["input"]["accepts_missing"] and set(masked["test"]["by_scenario"]) == {"print3x4", "limb6", "lead1"}
    assert masked["test"]["by_scenario"]["lead1"]["macro_auc"] < masked["test"]["by_scenario"]["limb6"]["macro_auc"]
    assert plain["test"]["by_scenario"] is None
    reg = Registry([tmp / "out", mdir])
    full = reg(_ecg(_real(10)))
    assert full["model"]["name"] == "t" and full["leads"]["scenario"] == "full"
    limb = _real(10)
    limb[:, 6:] = np.nan  # chest leads not recorded
    r = reg(_ecg(limb))
    assert r["model"]["name"] == "m" and r["status"] == "caution", r
    assert r["leads"]["scenario"] == "limb6"
    assert r["leads"]["test_macro_auc"] == pytest.approx(masked["test"]["by_scenario"]["limb6"]["macro_auc"])
    assert any("Read from 6 of 12 leads" in n for n in r["notes"])
    alone = Registry([tmp / "out"])(_ecg(limb))  # without a lead-presence-aware model: declined, with the reason
    assert alone["status"] == "refused" and "needs all 12 leads" in alone["reason"]


def test_lead_scenarios():
    from cardiosense_ml.diagnose import lead_scenario

    x = _real(10)
    assert lead_scenario(_ecg(x)) == "full"
    p = np.full_like(x, np.nan)
    for j in range(12):
        q = j // 3
        p[q * 1250:(q + 1) * 1250, j] = x[q * 1250:(q + 1) * 1250, j]
    p[:, 1] = x[:, 1]
    assert lead_scenario(_ecg(p)) == "print3x4"
    limb = x.copy()
    limb[:, 6:] = np.nan
    assert lead_scenario(_ecg(limb)) == "limb6"
    one = np.full_like(x, np.nan)
    one[:, 0] = x[:, 0]
    assert lead_scenario(_ecg(one)) == "lead1"
    odd = x.copy()
    odd[:, 9] = np.nan
    assert lead_scenario(_ecg(odd)) == "other"



def _printout(x):
    p = np.full_like(x, np.nan)
    n = len(x)
    for j in range(12):
        q = j // 3
        p[q * n // 4:(q + 1) * n // 4, j] = x[q * n // 4:(q + 1) * n // 4, j]
    p[:, 1] = x[:, 1]
    return p


def test_printouts_reach_the_lead_presence_aware_model_with_its_own_numbers(bundle, tmp_path):
    from cardiosense_ml import conformal
    from cardiosense_ml.diagnose import Diagnoser, Registry

    tmp, _, _ = bundle
    mdir, masked = _masked_bundle(tmp_path)
    sc = masked["test"]["by_scenario"]["print3x4"]
    assert len(sc["statements"]) == 3 and "0.1" in sc["conformal"]["fits"]
    pr = _ecg(_printout(_real(10)))
    r = Registry([tmp / "out", mdir])(pr)
    assert r["model"]["name"] == "m" and r["leads"]["scenario"] == "print3x4", r
    assert any("printout layout" in n for n in r["notes"])
    probs = np.array([0.0] * 3)
    for s_ in r["statements"]:
        j = [x["code"] for x in masked["statements"]].index(s_["code"])
        probs[j] = s_["probability"]
        assert s_["threshold"] == sc["statements"][j]["threshold"] and s_["test_auc"] == sc["statements"][j]["test"]["auc"]
    calls = conformal.spoken(probs, conformal.predict(probs[None], sc["conformal"]["fits"]["0.1"])[0])
    assert [s_["call"] for s_ in sorted(r["statements"], key=lambda s_: [x["code"] for x in masked["statements"]].index(s_["code"]))] == \
        [CALL_NAMES[int(c)] for c in calls]
    plain = Diagnoser(tmp / "out")(pr)  # the plain model declines and says why
    assert plain["status"] == "refused" and "only partly recorded" in plain["reason"]


def test_without_scenario_fits_only_probabilities_are_shown(bundle, tmp_path):
    from cardiosense_ml.diagnose import Diagnoser

    mdir, masked = _masked_bundle(tmp_path, with_val=False)
    assert masked["test"]["by_scenario"] is None
    limb = _real(10)
    limb[:, 6:] = np.nan
    r = Diagnoser(mdir)(_ecg(limb))
    assert r["leads"]["scenario"] == "limb6" and r["leads"]["test_macro_auc"] is None
    assert all(s_["call"] is None and s_["threshold"] is None and not s_["flagged"] for s_ in r["statements"])
    assert any("only probabilities are shown" in n for n in r["notes"])


def test_scenario_needs_the_printout_positions_not_just_coverage():
    from cardiosense_ml.diagnose import lead_scenario

    x = _real(10)
    sim = np.full_like(x, np.nan)
    sim[:1250] = x[:1250]  # every lead in the first quarter, then lead II alone: not the staggered 3x4
    sim[:, 1] = x[:, 1]
    assert lead_scenario(_ecg(sim)) == "other"
    assert lead_scenario(_ecg(_printout(x))) == "print3x4"
    short = x.copy()
    short[600:, 0] = np.nan  # lead I stops after 1.2 s: not "limb6" or "full"
    short[:, 6:] = np.nan
    assert lead_scenario(_ecg(short)) == "other"


def test_a_broken_model_file_fails_at_load(bundle, tmp_path):
    import hashlib
    import shutil

    from cardiosense_ml.diagnose import Diagnoser

    src, _, _ = bundle
    shutil.copytree(src / "out", tmp_path / "b")
    (tmp_path / "b" / "model.onnx").write_bytes(b"not an onnx model")
    bj = json.loads((tmp_path / "b" / "bundle.json").read_text())
    bj["model_sha256"] = hashlib.sha256(b"not an onnx model").hexdigest()  # the hash matches, the model is junk
    (tmp_path / "b" / "bundle.json").write_text(json.dumps(bj))
    with pytest.raises(Exception):
        Diagnoser(tmp_path / "b")


def test_calls_claim_no_more_than_the_guarantee():
    assert set(CALL_NAMES.values()) == {"likely", "unlikely", "can't tell"}


def test_baseline_wander_is_named(bundle):
    from cardiosense_ml.diagnose import Diagnoser

    tmp, _, _ = bundle
    x = _real(10)
    t = np.arange(len(x)) / 500
    x[:, 6] += 1.5 * np.sin(2 * np.pi * 0.2 * t)  # 3 mV peak-to-peak wander in V1
    r = Diagnoser(tmp / "out")(_ecg(x))
    assert r["status"] == "caution" and any("Baseline wander in V1" in n for n in r["notes"]), r["quality"]


def test_member_bundle_combines_models_through_the_serving_path(bundle, tmp_path):
    from cardiosense_ml import serving
    from cardiosense_ml.diagnose import Diagnoser, Registry, make_member_bundle
    from cardiosense_ml.evaluate import sigmoid
    from cardiosense_ml.export import export_founder_onnx, export_onnx
    from cardiosense_ml.nn.models import build

    tmp, runs, _ = bundle
    export_onnx([runs[0]], tmp_path / "scratch.onnx", logits=True)
    torch.manual_seed(0)
    fd = tmp_path / "founder"
    fd.mkdir()
    torch.save({"state_dict": build("ecgfounder", 3).eval().state_dict(), "classes": ["MI", "NORM", "STTC"],
                "mean": np.zeros(12, np.float32), "std": np.ones(12, np.float32), "config": {"arch": "ecgfounder"}},
               fd / "model.pt")
    export_founder_onnx([fd], tmp_path / "founder.onnx")
    rng = np.random.default_rng(3)
    vy = (rng.random((300, 3)) < 0.3).astype(int)
    ty = (rng.random((300, 3)) < 0.3).astype(int)
    vy[:5, 2], vy[5:, 2] = 1, 0
    z = lambda y, s: (y * 2.0 + rng.normal(0, s, y.shape)).astype(np.float32)
    models = [dict(name="ecgfounder", onnx=tmp_path / "founder.onnx", prep="ecgfounder", fs=500, max_seconds=10.0,
                   accepts_missing=False, val_z=z(vy, 1.0), test_z=z(ty, 1.0)),
              dict(name="resnet", onnx=tmp_path / "scratch.onnx", prep="scratch", fs=100, max_seconds=10.0,
                   accepts_missing=False, val_z=z(vy, 1.4), test_z=z(ty, 1.4))]
    b = make_member_bundle(tmp_path / "combined", name="combo", version="0", classes=["MI", "NORM", "STTC"],
                           names=None, models=models, val_y=vy, test_y=ty, n_boot=20)
    assert b["input"]["min_seconds"] == 10.0 and len(b["models"]) == 2 and b["test"]["combination_gain"]
    assert set(b["test"]["single_model_macro_auc"]) == {"ecgfounder", "resnet"}
    json.dumps(b, allow_nan=False)
    d = Diagnoser(tmp_path / "combined")
    ecg = _ecg(_real(12))
    r = d(ecg)
    assert r["status"] == "ok" and r["model"]["name"] == "combo", r
    want = []
    for m, spec in zip(b["models"], models):
        x, _ = serving.PREPROCESS[spec["prep"]](ecg, fs=spec["fs"], max_seconds=10.0)
        zz = ort.InferenceSession(str(tmp_path / "combined" / m["file"])).run(None, {
            ort.InferenceSession(str(tmp_path / "combined" / m["file"])).get_inputs()[0].name: x.T[None].astype(np.float32)})[0][0]
        want.append(sigmoid(zz / np.array(m["temperatures"])))
    got = {s_["code"]: s_["probability"] for s_ in r["statements"]}
    for j, c in enumerate(["MI", "NORM", "STTC"]):
        assert got[c] == pytest.approx(float(np.mean(want, axis=0)[j]), abs=1e-5)
    short = _ecg(_real(6))  # 6 s: the combined bundle needs 10 s, so the lighter bundle reads it
    reg = Registry([tmp_path / "combined", tmp / "out"])
    assert d.can_read(short) and reg.pick(short).bundle["name"] == "t"
    assert reg(short)["model"]["name"] == "t" and reg(ecg)["model"]["name"] == "combo"


def test_swapped_arm_electrodes_give_caution(bundle):
    from cardiosense_ml import reversal
    from cardiosense_ml.diagnose import Diagnoser
    from cardiosense_ml.io.readers import read_ecg

    tmp, _, _ = bundle
    hea = ML / "samples" / "ptbxl00057_norm.hea"
    e = read_ecg({hea.name: hea.read_bytes(), hea.with_suffix(".dat").name: hea.with_suffix(".dat").read_bytes()})
    d = Diagnoser(tmp / "out")
    assert not any("electrodes may be swapped" in n for n in d(e)["notes"])
    from dataclasses import replace

    swapped = replace(e, signal=reversal.swap(e.signal.astype(float), "LA-RA").astype(np.float32))
    r = d(swapped)
    assert r["status"] == "caution" and any("left and right arm" in n for n in r["notes"]), r["notes"]
    # the detail a body diagram is drawn from, and the same words in the notes
    assert d(e)["electrode_swaps"] == []
    assert [s["kind"] for s in r["electrode_swaps"]] == ["LA-RA"]
    s = r["electrode_swaps"][0]
    assert s["electrodes"] == ["LA", "RA"] and s["lead"] == "I" and s["certain"] is True
    for note in reversal.words(r["electrode_swaps"]):
        assert note in r["notes"], note


def _routed_bundle(bundle, tmp_path, above, replaces="t", name="t-wander"):
    """A routed member bundle (one scratch model) that replaces bundle "t" above `above` mV of wander."""
    from cardiosense_ml.diagnose import make_member_bundle
    from cardiosense_ml.export import export_onnx

    tmp, runs, _ = bundle
    onnx = tmp_path / f"{name}.onnx"
    if not onnx.exists():
        export_onnx([runs[1]], onnx, logits=True)
    rng = np.random.default_rng(4)
    vy = (rng.random((300, 3)) < 0.3).astype(int)
    ty = (rng.random((300, 3)) < 0.3).astype(int)
    z = lambda y: (y * 2.0 + rng.normal(0, 1.2, y.shape)).astype(np.float32)
    model = dict(name="resnet_wander", onnx=onnx, prep="scratch", fs=100, max_seconds=10.0, accepts_missing=False,
                 val_z=z(vy), test_z=z(ty))
    return make_member_bundle(tmp_path / name, name=name, version="0", classes=["MI", "NORM", "STTC"], names=None,
                              models=[model], val_y=vy, test_y=ty, n_boot=20,
                              route={"score": "wander_mV", "above": above, "replaces": replaces,
                                     "evidence": {"auc_served": 0.76, "auc_routed": 0.91}})


def _wandering(x, mv, fs=500):
    t = np.arange(len(x)) / fs
    return x + (mv / 2 * np.sin(2 * np.pi * 0.25 * t))[:, None]


def test_registry_routes_wandering_ecgs_to_the_routed_bundle(bundle, tmp_path):
    from cardiosense_ml import serving
    from cardiosense_ml.diagnose import Registry

    tmp, _, _ = bundle
    clean = _real(10)
    w0 = serving.wander_mV(_ecg(clean))
    above = w0 + 1.0  # this test ECG's own baseline stays below; 3 mV of added wander goes above
    b = _routed_bundle(bundle, tmp_path, above)
    assert b["route"]["above"] == above and b["route"]["replaces"] == "t"
    reg = Registry([tmp / "out", tmp_path / "t-wander"])
    assert [m.bundle["name"] for m in reg.models] == ["t"] and [m.bundle["name"] for m in reg.routed] == ["t-wander"]

    r = reg(_ecg(clean))
    assert r["model"]["name"] == "t" and r["routing"] is None
    assert not any("measured at" in n for n in r["notes"])

    wav = _ecg(_wandering(clean, 3.0))
    m, routed = reg.choose(wav)
    assert m.bundle["name"] == "t-wander" and reg.pick(wav) is m
    assert routed["from"] == "t" and routed["score"] == "wander_mV" and routed["value"] > above
    r = reg(wav)
    assert r["model"]["name"] == "t-wander" and r["routing"]["from"] == "t" and r["status"] == "caution"
    said = [n for n in r["notes"] if "Baseline wander measured at" in n]
    assert said and "0.91" in said[0] and "0.76" in said[0], r["notes"]
    json.dumps(r, allow_nan=False)


def test_routing_follows_the_bundle_that_would_read_the_ecg(bundle, tmp_path):
    """A routed bundle replaces one bundle only: an ECG read by another bundle is never routed, however it wanders."""
    from cardiosense_ml.diagnose import Registry

    tmp, _, _ = bundle
    _routed_bundle(bundle, tmp_path, 0.0, replaces="combo-not-loaded", name="other-wander")
    reg = Registry([tmp / "out", tmp_path / "other-wander"])  # its target is not loaded: logged, never used
    assert reg.routed == []
    r = reg(_ecg(_wandering(_real(10), 3.0)))
    assert r["model"]["name"] == "t" and r["routing"] is None


def test_routing_never_takes_the_reading_down(bundle, tmp_path, monkeypatch):
    from cardiosense_ml import serving
    from cardiosense_ml.diagnose import Registry

    tmp, _, _ = bundle
    _routed_bundle(bundle, tmp_path, 0.0)
    reg = Registry([tmp / "out", tmp_path / "t-wander"])
    wav = _ecg(_wandering(_real(10), 3.0))
    assert reg(wav)["model"]["name"] == "t-wander"

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(serving, "wander_mV", broken)
    assert reg(wav)["model"]["name"] == "t"
    monkeypatch.setattr(serving, "wander_mV", lambda *a, **k: float("nan"))
    assert reg(wav)["model"]["name"] == "t"


def test_routed_bundle_is_never_primary_or_picked_alone(bundle, tmp_path):
    from cardiosense_ml.diagnose import Registry

    tmp, _, _ = bundle
    _routed_bundle(bundle, tmp_path, 0.5)
    with pytest.raises(ValueError, match="primary"):
        Registry([tmp_path / "t-wander", tmp / "out"])
    with pytest.raises(ValueError, match="primary"):
        Registry([tmp_path / "t-wander"])
    _routed_bundle(bundle, tmp_path, 0.7, name="t-wander-2")
    with pytest.raises(ValueError, match="two routed"):
        Registry([tmp / "out", tmp_path / "t-wander", tmp_path / "t-wander-2"])


def test_routed_bundle_that_cannot_read_the_ecg_leaves_it_with_the_base(bundle, tmp_path):
    """A 2 s ECG: neither bundle reads it (both need 2.5 s), so it stays with the base and gets the base's reason."""
    from cardiosense_ml.diagnose import Registry

    tmp, _, _ = bundle
    _routed_bundle(bundle, tmp_path, 0.0)
    reg = Registry([tmp / "out", tmp_path / "t-wander"])
    short = _ecg(_wandering(_real(2), 3.0))
    r = reg(short)
    assert r["model"]["name"] == "t" and r["status"] == "refused" and r["routing"] is None


def test_route_must_be_well_formed(bundle, tmp_path):
    for bad, msg in (({"score": "noise", "above": 0.4, "replaces": "t"}, "unknown route score"),
                     ({"score": "wander_mV", "above": float("nan"), "replaces": "t"}, "finite"),
                     ({"score": "wander_mV", "above": -1, "replaces": "t"}, "finite"),
                     ({"score": "wander_mV", "above": 0.4, "replaces": ""}, "name the bundle")):
        with pytest.raises(ValueError, match=msg):
            from cardiosense_ml.diagnose import make_member_bundle

            make_member_bundle(tmp_path / "x", name="x", version="0", classes=["MI"], names=None, models=[],
                               val_y=np.zeros((3, 1)), test_y=np.zeros((3, 1)), route=bad)
