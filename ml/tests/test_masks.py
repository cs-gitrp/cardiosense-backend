"""Lead-presence masks, masked training, inference with NaN, and the browser export of masked models."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cardiosense_ml import masks


def test_scenarios():
    n = 1000
    full = masks.scenario_mask("full", n)
    assert full.sum() == n * 12
    p = masks.scenario_mask("print3x4", n)
    ii = masks.LEADS.index("II")
    assert p[:, ii].sum() == n  # rhythm strip
    for lead in ("I", "aVR", "V1", "V4"):
        assert p[:, masks.LEADS.index(lead)].sum() == n // 4
    assert p[:250, masks.LEADS.index("I")].all() and not p[250:, masks.LEADS.index("I")].any()
    assert p[750:, masks.LEADS.index("V6")].all() and not p[:750, masks.LEADS.index("V6")].any()
    assert masks.scenario_mask("lead1", n)[:, 1:].sum() == 0
    assert masks.scenario_mask("limb6", n)[:, 6:].sum() == 0
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert masks.scenario_mask("random", n, rng).sum() > 0
    seen = {masks.training_mask(n, rng).sum() for _ in range(200)}
    assert len(seen) > 3  # a real mixture, not one pattern
    x = np.ones((n, 12), np.float32)
    a = masks.apply(x, p)
    assert a.shape == (n, 24) and np.array_equal(a[:, 12:], p) and a[:, :12].sum() == p.sum()
    with pytest.raises(ValueError):
        masks.scenario_mask("nope", n)


def _tiny_cache(tmp_path, n=60):
    import pandas as pd

    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(0)
    y = np.array([i % 2 for i in range(n)])
    t = np.linspace(0, 10, 1000)
    x = np.stack([np.sin(2 * np.pi * (1.0 if yi else 1.6) * t)[:, None] * np.ones((1, 12)) + rng.normal(0, .3, (1000, 12))
                  for yi in y]).astype(np.float16)
    np.save(cache / "X100.npy", x)
    pd.DataFrame({"ecg_id": range(1, n + 1), "strat_fold": [1] * 40 + [9] * 10 + [10] * 10, "age": 50, "sex": 0,
                  "labels_superdiagnostic": ['["MI"]' if yi else '["NORM"]' for yi in y]}).to_csv(cache / "meta.csv", index=False)
    (cache / "manifest.json").write_text(json.dumps({"classes": {"superdiagnostic": ["MI", "NORM"]}}))
    return cache


def test_masked_training_infer_and_export(tmp_path):
    pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from cardiosense_ml.evaluate import evaluate
    from cardiosense_ml.export import check_parity, export_onnx
    from cardiosense_ml.infer import load_run, predict_logits
    from cardiosense_ml.train import TrainConfig, train

    cache = _tiny_cache(tmp_path)
    s = train(TrainConfig(task="superdiagnostic", arch="resnet1d_wang", epochs=2, batch_size=8, lr=3e-3,
                          num_workers=0, masked=True), cache, tmp_path / "out")
    assert s["run"] == "superdiagnostic_resnet1d_wang_masked_s0"
    assert set(s["test_macro_auc_by_scenario"]) == {"print3x4", "limb6", "lead1"}
    run = tmp_path / "out" / "runs" / s["run"]
    z = np.load(run / "predictions.npz")
    assert {"test_logits_print3x4", "test_logits_lead1", "val_logits_limb6"} <= set(z.files)

    model, ck, dev = load_run(run, "cpu")
    x = np.asarray(np.load(cache / "X100.npy")[:3], np.float32)
    x_nan = x.copy()
    x_nan[:, :, 6:] = np.nan              # chest leads missing
    x_nan[:, 500:, 0] = np.nan            # lead I only for the first 5 s
    out = predict_logits(model, ck, x_nan, dev)
    assert out.shape == (3, 2) and np.isfinite(out).all()

    meta = export_onnx([run], tmp_path / "m.onnx")
    assert meta["accepts_missing"] is True
    r = check_parity(tmp_path / "m.onnx", [run], x_nan)
    assert r["max_abs_diff"] < 1e-4, r
    r_full = check_parity(tmp_path / "m.onnx", [run], x)
    assert r_full["max_abs_diff"] < 1e-4, r_full

    reports = evaluate(tmp_path / "out" / "runs", cache / "meta.csv", tmp_path / "res", n_boot=30)
    assert set(reports[0]["missing_lead_scenarios"]) == {"print3x4", "limb6", "lead1"}


def test_unmasked_model_refuses_missing_leads(tmp_path):
    pytest.importorskip("torch")
    from cardiosense_ml.infer import load_run, predict_logits
    from cardiosense_ml.train import TrainConfig, train

    cache = _tiny_cache(tmp_path)
    s = train(TrainConfig(task="superdiagnostic", arch="resnet1d_wang", epochs=1, batch_size=8, num_workers=0),
              cache, tmp_path / "out")
    model, ck, dev = load_run(tmp_path / "out" / "runs" / s["run"], "cpu")
    x = np.asarray(np.load(cache / "X100.npy")[:2], np.float32)
    x[:, :, 3] = np.nan
    with pytest.raises(ValueError, match="all 12 leads"):
        predict_logits(model, ck, x, dev)
