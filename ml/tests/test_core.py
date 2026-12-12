"""Fast tests (no TensorFlow, no real data): readers, labels, splits, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardiosense_ml import metrics
from cardiosense_ml.data.ptbxl import PTBXL, zscore_per_record
from cardiosense_ml.data.wfdb_lite import read_header, read_record

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _write_record(base, sig_mv, gain=1000.0, fs=100):
    n, k = sig_mv.shape
    lines = [f"{base.name} {k} {fs} {n}"]
    lines += [f"{base.name}.dat 16 {gain:g}(0)/mV 16 0 0 0 0 {lead}" for lead in LEADS[:k]]
    base.with_suffix(".hea").write_text("\n".join(lines) + "\n")
    np.round(sig_mv * gain).astype("<i2").tofile(base.with_suffix(".dat"))


def test_wfdb_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 0.5, (1000, 12)).astype(np.float32)
    _write_record(tmp_path / "00001_lr", sig)
    hdr = read_header(tmp_path / "00001_lr.hea")
    assert hdr.n_leads == 12 and hdr.fs == 100 and hdr.gains[0] == 1000
    out, _ = read_record(tmp_path / "00001_lr")
    assert out.shape == (1000, 12)
    assert np.abs(out - sig).max() < 1e-3  # int16 quantisation at 1 uV


def test_wfdb_mat_with_offset(tmp_path):
    """Challenge-style .mat: format '16+24' means int16 samples after a 24-byte MATLAB header."""
    sig = np.arange(24, dtype=np.float32).reshape(2, 12) / 1000.0
    lines = ["A1 12 500 2"] + [f"A1.mat 16+24 1000/mV 16 0 0 0 0 L{i}" for i in range(12)]
    (tmp_path / "A1.hea").write_text("\n".join(lines) + "\n")
    (tmp_path / "A1.mat").write_bytes(b"x" * 24 + np.round(sig * 1000).astype("<i2").tobytes())
    out, hdr = read_record(tmp_path / "A1")
    assert hdr.byte_offset == 24 and hdr.file == "A1.mat"
    assert np.allclose(out, sig, atol=1e-6)


@pytest.fixture
def tiny_ptbxl(tmp_path):
    root = tmp_path / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
    (root / "records100").mkdir(parents=True)
    scp = pd.DataFrame(
        {
            "diagnostic": [1, 1, 1, np.nan, np.nan],
            "form": [np.nan, np.nan, np.nan, 1, np.nan],
            "rhythm": [np.nan, np.nan, np.nan, np.nan, 1],
            "diagnostic_class": ["NORM", "MI", "STTC", np.nan, np.nan],
            "diagnostic_subclass": ["NORM", "IMI", "STTC", np.nan, np.nan],
        },
        index=["NORM", "IMI", "NDT", "PVC", "SR"],
    )
    scp.to_csv(root / "scp_statements.csv")
    rows = []
    codes = [{"NORM": 100, "SR": 0}, {"IMI": 50}, {"NDT": 100, "PVC": 0}, {"SR": 0}, {"NORM": 80}, {"IMI": 100, "NORM": 20}]
    for i, c in enumerate(codes, start=1):
        _write_record(root / "records100" / f"{i:05d}_lr", np.full((1000, 12), i * 0.01, np.float32))
        rows.append({"ecg_id": i, "patient_id": float(100 + i // 2), "scp_codes": str(c),
                     "strat_fold": [1, 9, 10, 10, 2, 9][i - 1], "filename_lr": f"records100/{i:05d}_lr",
                     "filename_hr": f"records500/{i:05d}_hr"})
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    return tmp_path


def test_labels_and_splits(tiny_ptbxl):
    ds = PTBXL.load(tiny_ptbxl)  # finds the nested folder
    assert ds.version == "1.0.1"
    y, classes = ds.labels("superdiagnostic")
    assert classes == ["MI", "NORM", "STTC"]
    assert 4 not in y.index  # rhythm-only record has no diagnostic label
    assert y.loc[6, "MI"] == 1 and y.loc[6, "NORM"] == 1
    y_r, rc = ds.labels("rhythm")
    assert rc == ["SR"] and set(y_r.index) == {1, 4}
    sp = ds.official_split(y.index)
    assert list(sp["test"]) == [3] and set(sp["val"]) == {2, 6}
    yb = ds.legacy_binary()
    assert yb.loc[1] == 0 and yb.loc[6] == 1 and yb.loc[3] == 1
    x = ds.signals([1, 2])
    assert x.shape == (2, 1000, 12) and abs(float(x[1, 0, 0]) - 0.02) < 1e-3


def test_legacy_split_is_patient_disjoint(tiny_ptbxl):
    ds = PTBXL.load(tiny_ptbxl)
    ids = ds.meta.index
    sp = ds.legacy_split(ids)
    pats = {k: set(ds.meta.loc[v, "patient_id"]) for k, v in sp.items()}
    assert not (pats["train"] & pats["val"]) and not (pats["train"] & pats["test"])
    assert sum(len(v) for v in sp.values()) == len(ids)


def test_zscore():
    x = np.random.default_rng(1).normal(3, 2, (4, 1000, 12))
    z = zscore_per_record(x)
    assert np.allclose(z.mean(axis=1), 0, atol=1e-5) and np.allclose(z.std(axis=1), 1, atol=1e-4)


def test_metrics():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.6, 0.4, 0.3, 0.7])
    r = metrics.binary_report(y, p)
    assert r["auc"] == pytest.approx(0.8125)
    assert r["sensitivity"] == 0.75 and r["specificity"] == 0.75
    assert metrics.ece(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0  # p == 1 is kept, not dropped
    ci = metrics.bootstrap_ci(lambda a, b: metrics.binary_report(a, b)["auc"], y, p, n=200)
    assert ci["low"] <= r["auc"] <= ci["high"]
    ym = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    pm = np.array([[0.9, 0.2], [0.1, 0.8], [0.7, 0.6], [0.2, 0.1]])
    assert metrics.macro_auc(ym, pm) == 1.0


def test_evaluate_keeps_masked_and_plain_models_apart(tmp_path):
    import json

    from cardiosense_ml.evaluate import load_runs, model_key

    assert model_key({"task": "all", "arch": "resnet1d_wang"}) == ("all", "resnet1d_wang")
    assert model_key({"task": "all", "arch": "resnet1d_wang", "masked": True}) == ("all", "resnet1d_wang_masked")
    dirs = []
    for name, masked in [("a_s0", False), ("a_s1", False), ("a_masked_s0", True)]:
        d = tmp_path / name
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"run": name, "config": {"task": "all", "arch": "x", "masked": masked}}))
        np.savez(d / "predictions.npz", test_ids=np.arange(3))
        dirs.append(d)
    g = load_runs(dirs)
    assert sorted((k, len(v)) for k, v in g.items()) == [(("all", "x"), 2), (("all", "x_masked"), 1)]
    copy = tmp_path / "again" / "a_s0"
    copy.mkdir(parents=True)
    for f in ("summary.json", "predictions.npz"):
        (copy / f).write_bytes((dirs[0] / f).read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        load_runs(dirs + [copy])
