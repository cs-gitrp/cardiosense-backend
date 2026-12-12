"""End-to-end on a tiny synthetic PTB-XL: prepare -> train (CPU, 2 epochs) -> evaluate. Needs torch."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cardiosense_ml.nn.models import build  # noqa: E402


@pytest.mark.parametrize("arch,length", [("xresnet1d50", 250), ("inception1d", 250), ("resnet1d_wang", 250),
                                         ("ecgfounder", 5000)])
def test_model_shapes(arch, length):
    m = build(arch, 7).eval()
    with torch.no_grad():
        assert m(torch.randn(2, 12, length)).shape == (2, 7)


def test_ecgfounder_checkpoint_roundtrip(tmp_path):
    src = build("ecgfounder", 150)
    torch.save({"state_dict": src.state_dict()}, tmp_path / "ck.pth")
    dst = build("ecgfounder", 5, checkpoint=str(tmp_path / "ck.pth"))
    k = next(n for n in src.state_dict() if not n.startswith("dense."))
    assert torch.equal(src.state_dict()[k], dst.state_dict()[k])


def test_prepare_train_evaluate(tmp_path):
    from test_core import _write_record  # noqa: F401  (shared writer)
    import pandas as pd

    from cardiosense_ml.data.prepare import prepare
    from cardiosense_ml.evaluate import evaluate
    from cardiosense_ml.train import TrainConfig, train

    root = tmp_path / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    (root / "records100").mkdir(parents=True)
    (root / "records500").mkdir(parents=True)
    pd.DataFrame({"diagnostic": [1, 1], "form": [np.nan, np.nan], "rhythm": [np.nan, np.nan],
                  "diagnostic_class": ["NORM", "MI"], "diagnostic_subclass": ["NORM", "IMI"]},
                 index=["NORM", "IMI"]).to_csv(root / "scp_statements.csv")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(1, 121):
        sick = i % 2 == 0
        t = np.linspace(0, 10, 1000)
        base = np.sin(2 * np.pi * (1.0 if sick else 1.5) * t)[:, None] * np.ones((1, 12))
        sig = (base + rng.normal(0, 0.3, (1000, 12))).astype(np.float32)
        _write_record(root / "records100" / f"{i:05d}_lr", sig)
        _write_record(root / "records500" / f"{i:05d}_hr", np.repeat(sig, 5, axis=0), fs=500)
        rows.append({"ecg_id": i, "patient_id": float(i), "scp_codes": str({"IMI": 100} if sick else {"NORM": 100}),
                     "strat_fold": 10 if i > 100 else (9 if i > 80 else 1 + i % 8), "age": 30 + i % 50,
                     "sex": i % 2, "height": np.nan, "weight": np.nan, "site": 0, "device": "x",
                     "filename_lr": f"records100/{i:05d}_lr", "filename_hr": f"records500/{i:05d}_hr"})
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)

    cache = tmp_path / "cache"
    m = prepare(tmp_path, cache, workers=1)
    assert m["records"] == 120 and m["classes"]["superdiagnostic"] == ["MI", "NORM"]
    s = train(TrainConfig(task="superdiagnostic", arch="resnet1d_wang", epochs=2, batch_size=16, lr=3e-3,
                          num_workers=0), cache, tmp_path / "out")
    assert s["n"] == {"train": 80, "val": 20, "test": 20}
    train(TrainConfig(task="superdiagnostic", arch="resnet1d_wang", seed=1, epochs=2, batch_size=16, lr=3e-3,
                      num_workers=0), cache, tmp_path / "out")
    reports = evaluate(tmp_path / "out" / "runs", cache / "meta.csv", tmp_path / "res", n_boot=50)
    r = reports[0]
    assert r["seeds"] == 2 and 0 <= r["test_macro_auc"] <= 1
    assert (tmp_path / "res" / "figures" / "ptbxl_superdiagnostic_resnet1d_wang_ens2" / "reliability_calibrated.png").exists()
    assert json.loads((tmp_path / "res" / "ptbxl_superdiagnostic_resnet1d_wang_ens2.json").read_text())["seeds"] == 2
