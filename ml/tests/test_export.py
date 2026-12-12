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
