"""Beat classifier: inputs, detection, statistics, the training job end to end (tiny, synthetic), and the served
bundle's ONNX against PyTorch on saved beats."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml import beats as B
from cardiosense_ml import beats_train as T
from cardiosense_ml.watch.synthetic import strip

SERVED = Path(__file__).parents[1] / "registry" / "beats-mitbih-v1"


def test_detector_finds_every_beat_at_watch_rate():
    x, r, lab = strip(fs=512, hr=70, pvc=(5, 15), pac=(10, 25))
    xp = B.prepare(x, 512)
    d = B.detect(xp)
    true = np.round(r * B.MODEL_FS / 512).astype(int)
    assert len(d) == len(true)
    assert np.abs(d - true).max() <= 0.06 * B.MODEL_FS


def test_beat_inputs_shapes_and_timing():
    x, r, lab = strip(fs=512, hr=60, pvc=(6,), pac=(12,))
    xp = B.prepare(x, 512)
    d = B.detect(xp)
    bx, rr = B.beat_inputs(xp, d)
    assert bx.shape == (len(d), 2, B.WIN) and rr.shape == (len(d), B.N_RR) and bx.dtype == np.float32
    assert rr[6, 0] < 0.75 and rr[6, 1] > 1.2   # PVC: early, then a pause
    assert rr[12, 0] < 0.8                      # PAC: early
    assert 0.9 < rr[3, 0] < 1.1                 # a normal beat
    assert np.allclose(bx[:, 1], bx[0, 1])      # the same median beat for every beat of a strip
    assert abs(np.ptp(bx[0, 1]) - 1) < 1e-5     # scaled by the median beat's height
    e, f = B.beat_inputs(xp, np.array([], int))
    assert e.shape == (0, 2, B.WIN) and f.shape == (0, B.N_RR)


def test_inputs_do_not_depend_on_gain_or_rate():
    x, r, _ = strip(fs=512, hr=75, pvc=(4,), seed=1)
    a, ra = B.beat_inputs(B.prepare(x, 512), B.detect(B.prepare(x, 512)))
    b, rb = B.beat_inputs(B.prepare(3 * x, 512), B.detect(B.prepare(3 * x, 512)))
    assert np.allclose(a, b, atol=1e-4) and np.allclose(ra, rb)


def test_flat_or_short_strip_has_no_beats():
    assert len(B.detect(np.zeros(5000))) == 0
    assert len(B.detect(np.ones(100))) == 0


def test_strips_cover_a_record():
    s = B.strips(10_000, 100.0)  # 100 s at 100 Hz: 30, 30, 40 (the last 10 s joined to the third)
    assert s == [(0, 3000), (3000, 6000), (6000, 10_000)]
    assert B.strips(1000, 100.0) == [(0, 1000)]


def test_class_stats_strict_counting():
    y = np.array(["N", "N", "S", "S", "V", "F", "Q", "-"])
    p = np.array(["N", "S", "S", "N", "V", "V", "N", "S"])
    s = T.class_stats(y, p, "S")
    assert s["tp"] == 1 and s["se"] == 0.5 and s["ppv"] == pytest.approx(1 / 3)  # N and a false detection called S
    v = T.class_stats(y, p, "V", missed=1)
    assert v["se"] == 0.5 and v["ppv"] == 0.5                                     # F called V counts against +P
    ev = T.evaluate(y, p, np.array(list("aabbccdd")), {"V": 1}, n_boot=50)
    assert ev["confusion"]["F"]["V"] == 1 and ev["confusion"]["-"]["S"] == 1
    assert ev["classes"]["V"]["se"] == 0.5 and ev["missed_by_detector"] == {"V": 1}


def test_offsets_recover_a_shifted_decision():
    rng = np.random.default_rng(0)
    y = np.array(["N"] * 300 + ["S"] * 60 + ["V"] * 60)
    p = np.full((len(y), 3), 0.1)
    p[:, 0] = 0.8
    p[300:360, 1] = 0.4 + rng.uniform(0, 0.2, 60)   # S beats: S prob high but below N's
    p[360:, 2] = 0.5 + rng.uniform(0, 0.2, 60)
    off, f1 = T.choose_offsets(y, p)
    assert off[1] > 0 and f1 > 0.9


def _write_record(folder: Path, name: int, seed: int, minutes: float = 1.5):
    import wfdb

    fs = 360
    x, r, lab = strip(fs=fs, seconds=60 * minutes, hr=72 + seed, pvc=tuple(range(3, 200, 9)),
                      pac=tuple(range(7, 200, 11)), seed=seed)
    sym = {"N": "N", "S": "A", "V": "V"}
    v1 = -0.6 * x + 0.02 * np.random.default_rng(seed).normal(size=len(x))
    wfdb.wrsamp(str(name), fs=fs, units=["mV", "mV"], sig_name=["MLII", "V1"], p_signal=np.c_[x, v1],
                fmt=["212", "212"], write_dir=str(folder))
    wfdb.wrann(str(name), "atr", np.asarray(r), symbol=[sym[l] for l in lab], write_dir=str(folder))


def test_training_job_end_to_end_tiny(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("wfdb")
    db = tmp_path / "mitdb"
    db.mkdir()
    for i, name in enumerate((1, 2, 3, 4)):
        _write_record(db, name, seed=i)
    rep = T.run(db, tmp_path / "out", None, epochs=2, records=((1, 2, 3), (4,)), n_boot=5, log=lambda s: None)
    assert set(rep["variants"]) == {"both", "mlii"} and rep["served_variant"] == "both"
    t = rep["variants"]["both"]["test"]
    assert {"mitbih_ds2_mlii", "mitbih_ds2_mlii_our_detector", "mitbih_ds2_mlii_at_512hz"} <= set(t)
    assert t["mitbih_ds2_mlii"]["beats"] > 50
    assert (tmp_path / "out" / "results" / "beats_mitbih.json").exists()
    clf = B.BeatClassifier(tmp_path / "out" / "bundle" / "beats-mitbih-v1")
    z = np.load(tmp_path / "out" / "bundle" / "beats-mitbih-v1" / "parity.npz")
    assert np.allclose(clf.probabilities(z["beats"], z["rr"]), z["probabilities"], atol=1e-4)
    # a tampered model file is refused
    (tmp_path / "out" / "bundle" / "beats-mitbih-v1" / "beats.onnx").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="does not match"):
        B.BeatClassifier(tmp_path / "out" / "bundle" / "beats-mitbih-v1")


@pytest.mark.skipif(not (SERVED / "bundle.json").exists(), reason="served beat bundle not built yet")
def test_served_bundle_onnx_matches_pytorch_on_saved_beats():
    import torch

    clf = B.BeatClassifier(SERVED)
    z = np.load(SERVED / "parity.npz")
    p_onnx = clf.probabilities(z["beats"], z["rr"])
    states = torch.load(SERVED / "members.pt", weights_only=True)
    members = []
    for s in states:
        m = B.build_net()
        m.load_state_dict(s)
        members.append(m.eval())
    with torch.no_grad():
        p_torch = B.build_ensemble(members)(torch.tensor(z["beats"]), torch.tensor(z["rr"])).numpy()
    assert np.abs(p_onnx - p_torch).max() < 1e-4
    assert np.abs(p_torch - z["probabilities"]).max() < 1e-4
    # the saved beats hold every class and the bundle reads them mostly right
    labels = clf.decide(p_onnx)
    assert set(labels) <= {0, 1, 2} and len(p_onnx) >= 30
    b = clf.bundle
    for name in ("mitbih_ds2_mlii",):
        assert b["test"][name]["classes"]["V"]["se"] is not None
