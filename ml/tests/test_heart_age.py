"""Heart age: split, CODE-15% trimming, served-input parity, CQR, summaries and the served wrapper."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from cardiosense_ml import heart_age as H
from cardiosense_ml import serving
from cardiosense_ml.io.ecg import ECG, ECGInputError
from test_io import realistic


def test_split_is_by_patient_stable_and_near_the_planned_shares():
    ids = np.arange(40_000)
    parts = [H.split_of(i) for i in ids]
    assert parts == [H.split_of(int(i)) for i in ids]  # no state
    share = {p: parts.count(p) / len(parts) for p in ("train", "val", "calib", "test")}
    assert abs(share["train"] - 0.80) < 0.01 and abs(share["test"] - 0.10) < 0.01
    assert abs(share["val"] - 0.05) < 0.005 and abs(share["calib"] - 0.05) < 0.005


def test_code15_signal_drops_the_zero_padding_and_refuses_short_recordings():
    x = realistic(fs=400, seconds=10).astype(np.float32)[:4000]
    padded = np.zeros((4096, 12), np.float32)
    padded[48:4048] = x
    assert np.array_equal(H.code15_signal(padded), x.astype(np.float64))
    short = np.zeros((4096, 12), np.float32)
    short[600:3500] = x[:2900]  # a 7.25 s recording
    assert H.code15_signal(short) is None and H.code15_input(short) is None
    assert H.code15_signal(np.zeros((4096, 12))) is None


def test_fast_median_filter_is_exactly_scipy_medfilt():
    pytest.importorskip("bottleneck")
    from scipy.signal import medfilt

    x = np.random.default_rng(0).standard_normal((12, 5000)).cumsum(1)
    assert np.array_equal(H._median_filter(x, 201), np.stack([medfilt(r, kernel_size=201) for r in x]))


def test_founder_input_is_the_served_ecgfounder_input():
    x = realistic(fs=500, seconds=12).astype(np.float32)
    ecg = ECG(signal=x, fs=500.0, source="t")
    assert np.abs(H.founder_input(ecg) - serving.ecgfounder(ecg)[0]).max() < 1e-5
    e400 = ECG(signal=realistic(fs=400, seconds=10).astype(np.float32)[:4000], fs=400.0, source="t")
    assert np.abs(H.founder_input(e400) - serving.ecgfounder(e400)[0]).max() < 1e-5
    with pytest.raises(ECGInputError, match="exactly 10 s"):
        H.founder_input(ECG(signal=x[:4000], fs=500.0, source="t"))
    gap = x.copy()
    gap[:, 3] = np.nan
    with pytest.raises(ECGInputError, match="all 12 leads"):
        H.founder_input(ECG(signal=gap, fs=500.0, source="t"))


def _toy(n, seed=0, width=8.0):
    rng = np.random.default_rng(seed)
    age = rng.uniform(17, 90, n)
    mid = age + rng.normal(0, 7, n)
    return age, np.stack([mid - width, mid, mid + width], 1)


def test_cqr_reaches_the_target_coverage_on_fresh_data():
    age_c, q_c = _toy(4000, 0)
    qhat = H.cqr_qhat(q_c, age_c)
    assert qhat > 0  # the raw quantiles were too narrow, so CQR widens them
    age_t, q_t = _toy(20000, 1)
    cov = H.summary(age_t, q_t, qhat)["coverage"]
    assert abs(cov - 0.90) < 0.01
    s = np.sort(H.cqr_scores(q_c, age_c))
    assert qhat == s[math.ceil(4001 * 0.9) - 1]
    with pytest.raises(ValueError):
        H.cqr_qhat(q_c[:5], age_c[:5])


def test_coverage_table_and_acceptance_rule():
    age, q = _toy(6000, 2)
    male = np.arange(6000) % 2 == 0
    qhat = H.cqr_qhat(*_toy(4000, 3)[::-1])
    t = H.coverage_table(age, q, qhat, male, extra={"first_half": np.arange(6000) < 3000})
    assert t["by_sex"]["male"]["n"] == 3000 and set(t["by_age"]) == {"16-29", "30-44", "45-59", "60-74", "75+"}
    assert sum(v["n"] for v in t["by_age"].values()) == 6000 and t["first_half"]["n"] == 3000
    lo, hi = t["overall"]["coverage_ci95"]
    assert lo < t["overall"]["coverage"] < hi
    assert t["overall"]["gap_percentiles"]["50"] == pytest.approx(np.median(q[:, 1] - age))
    a = H.acceptance(t)
    assert a["all_passed"] and set(a["passed"]) == {"overall", "male", "female"}
    t["by_sex"]["female"]["coverage"] = 0.86
    assert not H.acceptance(t)["all_passed"]


def test_age_net_quantiles_never_cross():
    torch = pytest.importorskip("torch")
    net = H.age_net(None).eval()
    with torch.no_grad():
        q = net(torch.randn(2, 12, 5000))
    assert q.shape == (2, 3) and bool((q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all())
    loss = H.pinball(q, torch.tensor([40.0, 70.0]))
    assert float(loss) >= 0


class _Sess:
    def run(self, _out, feed):
        (x,) = feed.values()
        assert x.shape == (1, 12, 5000) and x.dtype == np.float32
        return [np.array([[41.2, 52.6, 63.9]], np.float32)]


def test_served_wrapper_rounds_the_range_outwards_and_checks_the_file(tmp_path):
    (tmp_path / "m.onnx").write_bytes(b"not really a model")
    sha = H._sha256(tmp_path / "m.onnx")
    bundle = {"name": "heart-age", "version": "1.0.0", "model": {"file": "m.onnx", "sha256": sha},
              "conformal": {"qhat_years": 2.5, "calibrated_on": "CODE-15% calibration part"},
              "results": {"test": {"overall": {"coverage": 0.901}}}, "note": "A range, not a diagnosis."}
    (tmp_path / "bundle.json").write_text(json.dumps(bundle))
    ha = H.HeartAge(tmp_path)
    ha._sess = _Sess()
    r = ha(ECG(signal=realistic(fs=500, seconds=10).astype(np.float32), fs=500.0, source="t"))
    assert r["estimate_years"] == 53 and r["interval_90"] == [38, 67]
    assert r["coverage_test"] == 0.901 and r["model"] == {"name": "heart-age", "version": "1.0.0"}
    ha._sess = type("S", (), {"run": lambda self, o, f: [np.array([[10.0, 18.0, 30.0]], np.float32)]})()
    assert ha(ECG(signal=realistic(fs=500, seconds=10).astype(np.float32), fs=500.0, source="t"))["interval_90"][0] == 16
    bundle["model"]["sha256"] = "0" * 64
    (tmp_path / "bundle.json").write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="SHA-256"):
        H.HeartAge(tmp_path)


def _results(tmp_path, passed=True):
    (tmp_path / "heart_age.onnx").write_bytes(b"model bytes")
    cov = {"overall": 0.901, "male": 0.899, "female": 0.903}
    age, q = _toy(3000, 5)
    test = H.coverage_table(age, q, 3.0, np.arange(3000) % 2 == 0)
    r = {"created": "2026-12-18", "data": {"test_n": 3000}, "test": test,
         "acceptance": {"coverage": cov, "all_passed": passed},
         "conformal": {"alpha": 0.1, "qhat_years": 3.0, "n_calib": 15000},
         "external": {"ptbxl_fold10": {"n_listed": 10, "n_read": 9, **test}},
         "comparison_absolute_residual": {"qhat_years": 15.0}, "reference_nn_predicted_age_mae_test": 7.0,
         "export": {"sha256": H._sha256(tmp_path / "heart_age.onnx"), "parity_max_abs_years": 0.001}}
    (tmp_path / "results.json").write_text(json.dumps(r))
    return tmp_path / "results.json", tmp_path / "heart_age.onnx"


def test_make_bundle_ships_only_what_passed_and_was_measured(tmp_path):
    res, onnx = _results(tmp_path)
    b = H.make_bundle(res, onnx, tmp_path / "out")
    assert (tmp_path / "out" / "heart_age.onnx").read_bytes() == b"model bytes"
    assert b["conformal"]["qhat_years"] == 3.0 and "15,000" in b["conformal"]["calibrated_on"]
    assert b["results"]["external"]["ptbxl_fold10"]["n_read"] == 9 and b["card"]["limits"]
    assert H.HeartAge(tmp_path / "out").qhat == 3.0  # loads: the SHA-256 matches
    res, onnx = _results(tmp_path / "failed", passed=False) if (tmp_path / "failed").mkdir() is None else (None, None)
    with pytest.raises(ValueError, match="stays off"):
        H.make_bundle(res, onnx, tmp_path / "out2")
    onnx.write_bytes(b"other")
    r = json.loads(res.read_text())
    r["acceptance"]["all_passed"] = True
    res.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="not the file"):
        H.make_bundle(res, onnx, tmp_path / "out3")


def test_a_reading_says_what_the_test_showed_at_that_age_and_refuses_children(tmp_path):
    from dataclasses import replace

    from cardiosense_ml.io.ecg import ECGInputError

    res, onnx = _results(tmp_path)
    H.make_bundle(res, onnx, tmp_path / "out")
    ha = H.HeartAge(tmp_path / "out")
    ha._sess = _Sess()
    e = ECG(signal=realistic(fs=500, seconds=10).astype(np.float32), fs=500.0, source="t")
    r = ha(e)
    assert r["for_your_age"] is None  # age unknown: nothing to compare with
    cov = ha.bundle["results"]["external"]["ptbxl_fold10"]["overall"]["coverage"]
    assert r["coverage_external"] == [cov, cov]
    old = ha(replace(e, age=80))["for_your_age"]
    want = ha.bundle["results"]["test"]["by_age"]["75+"]
    assert old["band"] == "75+" and old["usual_gap_years"] == want["gap_percentiles"]["50"]
    assert ha(replace(e, age=300))["for_your_age"] is None  # PTB-XL writes 300 for "over 89"
    with pytest.raises(ECGInputError, match="under-17"):
        ha(replace(e, age=12))
