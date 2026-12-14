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


def test_divergence_is_caught(tmp_path, monkeypatch):
    """A run whose numbers blow up must stop with a clear error, never write results."""
    import cardiosense_ml.train as tr

    cache = tmp_path / "cache"
    n = 60
    (cache).mkdir()
    np.save(cache / "X100.npy", np.random.default_rng(0).normal(0, 1, (n, 1000, 12)).astype(np.float16))
    import pandas as pd
    pd.DataFrame({"ecg_id": range(1, n + 1), "strat_fold": [1] * 40 + [9] * 10 + [10] * 10, "age": 50, "sex": 0,
                  "labels_superdiagnostic": ['["MI"]', '["NORM"]'] * (n // 2)}).to_csv(cache / "meta.csv", index=False)
    (cache / "manifest.json").write_text(json.dumps({"classes": {"superdiagnostic": ["MI", "NORM"]}}))

    from cardiosense_ml.nn import models

    original = models.build

    def poisoned(arch, n_classes, checkpoint=None, c_in=12):
        m = original(arch, n_classes, checkpoint, c_in=c_in)
        torch.nn.init.constant_(next(m.parameters()), float("nan"))
        return m

    monkeypatch.setattr(models, "build", poisoned, raising=True)
    with pytest.raises(RuntimeError, match="diverged|not finite"):
        tr.train(tr.TrainConfig(task="superdiagnostic", arch="resnet1d_wang", epochs=1, batch_size=8, num_workers=0),
                 cache, tmp_path / "out")
    assert not (tmp_path / "out" / "runs" / "superdiagnostic_resnet1d_wang_s0" / "summary.json").exists()


def test_split_plan_balances_gpus():
    from cardiosense_ml.runner import split_plan

    plan = [{"task": t, "arch": a, "epochs": 50} for t in ("all", "form") for a in ("xresnet1d101", "inception1d", "resnet1d_wang")]
    groups = split_plan(plan, 2)
    assert len(groups) == 2 and sorted(len(g) for g in groups) == [3, 3]
    assert sum(len(g) for g in groups) == len(plan)
    assert split_plan(plan[:1], 2) == [plan[:1]]


def test_early_stopping(tmp_path):
    from cardiosense_ml.train import TrainConfig, train

    cache = tmp_path / "cache"
    cache.mkdir()
    n = 60
    np.save(cache / "X100.npy", np.random.default_rng(0).normal(0, 1, (n, 1000, 12)).astype(np.float16))
    import pandas as pd
    pd.DataFrame({"ecg_id": range(1, n + 1), "strat_fold": [1] * 40 + [9] * 10 + [10] * 10, "age": 50, "sex": 0,
                  "labels_superdiagnostic": ['["MI"]', '["NORM"]'] * (n // 2)}).to_csv(cache / "meta.csv", index=False)
    (cache / "manifest.json").write_text(json.dumps({"classes": {"superdiagnostic": ["MI", "NORM"]}}))
    s = train(TrainConfig(task="superdiagnostic", arch="resnet1d_wang", epochs=30, patience=2, batch_size=8,
                          lr=1e-4, num_workers=0), cache, tmp_path / "out")  # pure noise: no real improvement
    assert s["stopped_early"] and s["epochs_run"] < 30


def test_run_specs_worker_cli(tmp_path):
    """The per-GPU worker is a separate process; check its command line end to end (CPU)."""
    import subprocess
    import sys
    import time

    import pandas as pd

    cache = tmp_path / "cache"
    cache.mkdir()
    n = 40
    np.save(cache / "X100.npy", np.random.default_rng(0).normal(0, 1, (n, 1000, 12)).astype(np.float16))
    pd.DataFrame({"ecg_id": range(1, n + 1), "strat_fold": [1] * 24 + [9] * 8 + [10] * 8, "age": 50, "sex": 0,
                  "labels_superdiagnostic": ['["MI"]', '["NORM"]'] * (n // 2)}).to_csv(cache / "meta.csv", index=False)
    (cache / "manifest.json").write_text(json.dumps({"classes": {"superdiagnostic": ["MI", "NORM"]}}))
    specs = tmp_path / "specs.json"
    specs.write_text(json.dumps([{"task": "superdiagnostic", "arch": "resnet1d_wang", "epochs": 1, "batch_size": 8,
                                  "num_workers": 0}]))
    root = str(__import__("pathlib").Path(__file__).parents[1])
    r = subprocess.run([sys.executable, "-m", "cardiosense_ml", "run-specs", "--specs", str(specs), "--cache", str(cache),
                        "--out", str(tmp_path / "out"), "--deadline", str(time.time() + 600)],
                       cwd=root, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    assert (tmp_path / "out" / "runs" / "superdiagnostic_resnet1d_wang_s0" / "summary.json").exists()


def test_wander_augmentation_is_slow_bounded_and_varies_by_lead():
    from cardiosense_ml.train import augment_wander

    rng = np.random.default_rng(0)
    for _ in range(20):
        w = augment_wander(1000, 100.0, rng)
        assert w.shape == (1000, 12) and np.isfinite(w).all() and np.abs(w).max() <= 2.5 * 1.6
        x = w[:, 0] - w[:, 0].mean()
        power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2  # Hann window: no leakage from the 10 s cut
        f = np.fft.rfftfreq(1000, 1 / 100)
        assert power[f > 1.0].sum() < 0.01 * power.sum() + 1e-9  # the energy is below 1 Hz
    assert not np.allclose(w[:, 0], w[:, 5])  # leads differ


def test_training_with_wander_runs_and_names_the_run(tmp_path, monkeypatch):
    import cardiosense_ml.train as tr

    cache = tmp_path / "cache"
    cache.mkdir()
    n = 40
    np.save(cache / "X100.npy", np.random.default_rng(0).normal(0, 1, (n, 1000, 12)).astype(np.float16))
    import pandas as pd
    pd.DataFrame({"ecg_id": range(1, n + 1), "strat_fold": [1] * 24 + [9] * 8 + [10] * 8, "age": 50, "sex": 0,
                  "labels_superdiagnostic": ['["MI"]', '["NORM"]'] * (n // 2)}).to_csv(cache / "meta.csv", index=False)
    (cache / "manifest.json").write_text(json.dumps({"classes": {"superdiagnostic": ["MI", "NORM"]}}))
    calls = []
    real = tr.augment_wander
    monkeypatch.setattr(tr, "augment_wander", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    s = tr.train(tr.TrainConfig(task="superdiagnostic", arch="resnet1d_wang", epochs=1, batch_size=8, num_workers=0,
                                wander=1.0, tag="wander"), cache, tmp_path / "out")
    assert s["run"] == "superdiagnostic_resnet1d_wang_s0_wander" and len(calls) >= 24  # every training record
