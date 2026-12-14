"""ONNX export: the browser graph must give the same probabilities as the evaluation path, at any length."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")


def _fake_run(tmp_path, seed, classes=("MI", "NORM", "STTC")):
    from cardiosense_ml.nn.models import build

    torch.manual_seed(seed)
    m = build("resnet1d_wang", len(classes)).eval()
    for mod in m.modules():  # non-trivial BatchNorm statistics, like a trained model
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
    d = tmp_path / f"run{seed}"
    d.mkdir()
    rng = np.random.default_rng(seed)
    torch.save({"state_dict": m.state_dict(), "classes": list(classes), "mean": rng.normal(0, 0.1, 12).astype(np.float32),
                "std": rng.uniform(0.1, 0.3, 12).astype(np.float32),
                "config": {"arch": "resnet1d_wang", "window": 250, "stride": 125}}, d / "model.pt")
    return d


def test_export_parity_ensemble_and_lengths(tmp_path):
    from cardiosense_ml.export import check_parity, export_onnx

    runs = [_fake_run(tmp_path, 0), _fake_run(tmp_path, 1)]
    temps = np.array([1.3, 0.8, 1.1], np.float32)
    meta = export_onnx(runs, tmp_path / "m.onnx", temperatures=temps)
    assert meta["classes"] == ["MI", "NORM", "STTC"] and json.loads((tmp_path / "m.json").read_text())["window"] == 250
    rng = np.random.default_rng(3)
    assert not (tmp_path / "m.onnx.data").exists()  # one self-contained file for the browser
    for length in (1000, 320, 2500, 250):  # 10 s, 3.2 s, 25 s, the 2.5 s minimum
        x = rng.normal(0, 0.3, (4, length, 12)).astype(np.float32)
        r = check_parity(tmp_path / "m.onnx", runs, x, temps)
        assert r["max_abs_diff"] < 1e-5, (length, r)


def test_export_rejects_mismatched_members(tmp_path):
    from cardiosense_ml.export import export_onnx

    a = _fake_run(tmp_path, 0)
    b = _fake_run(tmp_path, 1, classes=("A", "B", "C"))
    with pytest.raises(ValueError, match="disagree"):
        export_onnx([a, b], tmp_path / "x.onnx")


def _masked_run(tmp_path, seed, classes=("MI", "NORM", "STTC")):
    from cardiosense_ml.nn.models import build

    torch.manual_seed(seed)
    m = build("resnet1d_wang", len(classes), c_in=24).eval()
    d = tmp_path / f"masked{seed}"
    d.mkdir()
    rng = np.random.default_rng(seed)
    torch.save({"state_dict": m.state_dict(), "classes": list(classes), "mean": rng.normal(0, 0.1, 12).astype(np.float32),
                "std": rng.uniform(0.1, 0.3, 12).astype(np.float32),
                "config": {"arch": "resnet1d_wang", "window": 250, "stride": 125, "masked": True}}, d / "model.pt")
    return d


def test_masked_empty_windows_do_not_vote_and_inf_is_missing(tmp_path):
    from cardiosense_ml.export import check_parity, export_onnx
    from cardiosense_ml.infer import load_run, predict_logits

    run = _masked_run(tmp_path, 0)
    export_onnx([run], tmp_path / "m.onnx")
    x = np.full((1, 1000, 12), np.nan, np.float32)
    x[0, :500, 0] = np.random.default_rng(1).normal(0, 0.3, 500)  # lead I for the first 5 s only
    assert check_parity(tmp_path / "m.onnx", [run], x)["max_abs_diff"] < 1e-5
    m, ck, dev = load_run(run, "cpu")
    # the empty windows (starting at 5 s and later) must not change the answer: same as the first 5 s alone
    assert np.allclose(predict_logits(m, ck, x, dev), predict_logits(m, ck, x[:, :500 + 125], dev), atol=1e-5)
    y = x.copy()
    y[0, 600:700, 3] = np.inf  # inf is "not recorded", in both paths
    assert np.allclose(predict_logits(m, ck, y, dev), predict_logits(m, ck, x, dev), atol=1e-6)
    assert check_parity(tmp_path / "m.onnx", [run], y)["max_abs_diff"] < 1e-5
    with pytest.raises(ValueError, match="no recorded samples"):
        predict_logits(m, ck, np.full((1, 1000, 12), np.nan, np.float32), dev)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    assert np.isnan(sess.run(None, {"ecg_mv_100hz": np.full((1, 12, 1000), np.nan, np.float32)})[0]).all()


def test_short_records_and_mixed_windows_are_refused(tmp_path):
    from cardiosense_ml.export import export_onnx
    from cardiosense_ml.infer import load_run, predict_logits

    run = _fake_run(tmp_path, 0)
    m, ck, dev = load_run(run, "cpu")
    with pytest.raises(ValueError, match="at least 250 samples"):
        predict_logits(m, ck, np.zeros((1, 200, 12), np.float32), dev)
    other = _fake_run(tmp_path, 1)
    ck2 = torch.load(other / "model.pt", weights_only=False)
    ck2["config"]["stride"] = 250
    torch.save(ck2, other / "model.pt")
    with pytest.raises(ValueError, match="window/stride"):
        export_onnx([run, other], tmp_path / "x.onnx")


def test_logits_output_matches_probabilities(tmp_path):
    from cardiosense_ml.export import export_onnx

    run = _fake_run(tmp_path, 0)
    temps = np.array([1.3, 0.8, 1.1], np.float32)
    export_onnx([run], tmp_path / "p.onnx", temperatures=temps)
    meta = export_onnx([run], tmp_path / "z.onnx", temperatures=temps, logits=True)
    assert "logits" in meta["output"]
    x = np.random.default_rng(0).normal(0, 0.3, (1, 12, 700)).astype(np.float32)
    p = ort.InferenceSession(str(tmp_path / "p.onnx")).run(None, {"ecg_mv_100hz": x})[0]
    z = ort.InferenceSession(str(tmp_path / "z.onnx")).run(None, {"ecg_mv_100hz": x})[0]
    assert np.allclose(1 / (1 + np.exp(-z)), p, atol=1e-6)


def test_founder_export_parity(tmp_path):
    from cardiosense_ml.export import export_founder_onnx, founder_parity
    from cardiosense_ml.nn.models import build

    torch.manual_seed(0)
    m = build("ecgfounder", 3).eval()
    d = tmp_path / "founder"
    d.mkdir()
    torch.save({"state_dict": m.state_dict(), "classes": ["A", "B", "C"], "mean": np.zeros(12, np.float32) + 0.01,
                "std": np.ones(12, np.float32) * 0.9, "config": {"arch": "ecgfounder"}}, d / "model.pt")
    meta = export_founder_onnx([d], tmp_path / "f.onnx")
    x = np.random.default_rng(1).normal(0, 1, (2, 5000, 12)).astype(np.float32)
    r = founder_parity(tmp_path / "f.onnx", [d], x)
    assert r["max_abs_diff"] < 1e-3 and meta["classes"] == ["A", "B", "C"], r
