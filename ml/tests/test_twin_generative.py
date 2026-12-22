"""The generative twin's parts (twin/generative.py, generative_eval.py): regions, sampling, and the three checks' tools.
The trained model and its results come from kaggle/job_twin_diffusion.py."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cardiosense_ml.delineation.measure_learned import onnx_runner  # noqa: E402
from cardiosense_ml.twin import build as T  # noqa: E402
from cardiosense_ml.twin import compare as C  # noqa: E402
from cardiosense_ml.twin import generative as G  # noqa: E402
from cardiosense_ml.twin import generative_eval as E  # noqa: E402
from cardiosense_ml.twin import library as Lb  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(scope="module")
def beats():
    names = [s["name"] for s in json.loads((SAMPLES / "index.json").read_text())]
    rows = [T.describe_record((int(n[5:10]), str(SAMPLES / n), "m", 60.0)) for n in names]
    b = Lb.rows_to_arrays([{**r["d"], "ecg_id": r["ecg_id"], "age": 60.0, "sex": 0} for r in rows])
    codes = [{"NORM", "SR"}, {"AFIB"}, {"CLBBB"}, {"CRBBB", "LAFB"}] + [{"IMI"}] * (len(rows) - 4)
    cls = {"NORM": "NORM", "CLBBB": "CD", "CRBBB": "CD", "LAFB": "CD", "IMI": "MI"}
    clean = np.array([True] + [False] * (len(rows) - 1))
    return G.Beats(b, codes, cls, clean), b


def test_twelve_leads_follow_from_eight(beats):
    bt, b = beats
    w = Lb.unpack(b["wave"])
    got = G.twelve(bt.mv)
    assert got.shape == (len(w), 12, G.N)
    quiet = slice(5, -5)  # the median of a sum is not quite the sum of medians: close, not equal
    from cardiosense_ml.measure import LEADS
    full = w[:1]
    for j, lead in enumerate(LEADS[2:6], start=2):
        one = full.copy()
        one[:, :, 0] = full[:, :, j]  # filter lead j exactly as the model's leads are
        assert np.abs(got[0, j, quiet] - G.to_model(one)[0, 0, quiet]).max() < 0.06, lead


def test_classes_and_covariates(beats):
    bt, _ = beats
    assert bt.y[0].tolist() == [1, 0, 0, 0, 0, 1] and bt.y[2].tolist() == [0, 0, 0, 1, 0, 0]
    assert np.isfinite(bt.cov).all() and bt.known[1, G.COV.index("pr")] == 0  # atrial fibrillation: PR unknown
    assert bt.x.shape[1:] == (8, G.PAD)


def test_regions():
    off = 70
    p, q, s = (G.region_mask((r,), off) for r in G.REGIONS)
    assert (p + q + s).max() == 1 and (p + q + s).sum() == G.PAD  # no overlap, nothing left out
    assert p[:G.ON - G.MARGIN].all() and not p[G.ON - G.MARGIN:].any()
    assert s[off:].all() and not s[:off].any()
    assert G.abnormal_regions({"1AVB", "SR"}) == ("P",) and G.abnormal_regions({"CLBBB"}) == ("QRS", "STT")
    assert G.abnormal_regions({"INVT", "1AVB"}) == ("P", "STT") and G.abnormal_regions({"AFIB"}) == ()
    assert not G.QRS_CODES & G.STT_CODES


def test_sampling_changes_only_the_region(beats):
    bt, _ = beats
    torch.manual_seed(0)
    net = G.build_unet(ch=(16, 16, 16, 16), emb=32).eval()
    x = torch.as_tensor(bt.x[:3])
    m = torch.as_tensor(np.stack([G.region_mask(r, 70) for r in (("P",), ("STT",), G.REGIONS)]))
    y = torch.as_tensor(bt.y[:3])
    args = (torch.as_tensor(bt.cov[:3]), torch.as_tensor(bt.known[:3]), y)
    with torch.no_grad():
        out = G.sample(net, x, m, *args, steps=4, guidance=2.0)
        poked = x + 100 * m[:, None]  # what is under the mask is never seen
        torch.manual_seed(1)
        a = G.sample(net, x, m, *args, steps=2)
        torch.manual_seed(1)
        b = G.sample(net, poked, m, *args, steps=2)
    keep = (1 - m)[:, None].bool().expand_as(x)
    assert torch.equal(out[keep], x[keep]) and not torch.allclose(out, x) and torch.isfinite(out).all()
    assert torch.allclose(a, b)


def test_the_loss_learns(beats):
    bt, _ = beats
    torch.manual_seed(0)
    net = G.build_unet(ch=(32, 32, 32, 32), emb=64, dropout=0.0)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    x = torch.as_tensor(bt.x[:8])
    m = torch.as_tensor(np.stack([G.region_mask(("QRS", "STT"), int(o)) for o in bt.off[:8]]))
    fix = (torch.as_tensor(bt.cov[:8]), torch.as_tensor(bt.known[:8]), torch.as_tensor(bt.y[:8]), torch.ones(8))
    losses = []
    for _ in range(60):
        loss = G.diffusion_loss(net, x, m, *fix, torch.full((8,), 0.5), torch.randn(8, 8, G.PAD)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:5])


def test_measuring_a_model_beat_agrees_with_the_reading(beats):
    bt, b = beats
    run = onnx_runner()
    qrs = Lb.IVS.index("qrs_ms")
    diffs = []
    for i in range(len(bt.mv)):
        m = E.measure_beat(bt.mv[i], float(b["intervals"][i, 0]), run)
        assert m is not None
        diffs.append(abs(m["intervals"]["qrs_ms"] - b["intervals"][i, qrs]))
    assert np.median(diffs) < 8


def test_confinement_is_about_the_labels_segments(beats):
    bt, b = beats
    run = onnx_runner()
    before = E.measure_beat(bt.mv[0], float(b["intervals"][0, 0]), run)
    flip = bt.mv[0].copy()
    off = int(bt.off[0]) + 12
    flip[:, off:] *= -1.5
    after = E.measure_beat(flip, float(b["intervals"][0, 0]), run)
    usual = {C.key(f, l): 0.01 for s in C.SEGMENTS for f in C.FEATURES[s][1] for l in (None, *C.LEADS)}
    cal = {"usual": {**usual, "pr_ms": 20.0, "qrs_ms": 20.0, "qtc_ms": 60.0}, "segment_max": {s: 2.0 for s in C.SEGMENTS}}
    r = E.confined(before, after, {"INVT"}, cal)
    assert r["confined"] and "T" in r["notable"]
    r = E.confined(before, after, {"1AVB"}, cal)
    assert not r["confined"] and "T" in r["outside"]
    assert E.confined(before, before, {"1AVB"}, cal) == {"confined": True, "notable": [], "outside": []}


def test_pairs_match_sex_and_use_each_real_beat_once():
    rng = np.random.default_rng(0)
    g, r = rng.normal(size=(50, 3)), rng.normal(size=(20, 3))
    sg, sr = np.arange(50) % 2, np.arange(20) % 2
    a, b = E.matched_pairs(g, sg, r, sr)
    assert len(a) == 20 == len(set(b)) == len(set(a)) and (sg[a] == sr[b]).all()


def test_realism_separates_the_obvious_and_not_the_identical():
    rng = np.random.default_rng(0)
    make = lambda n, f: (np.sin(np.linspace(0, 6, G.N))[None, None] * rng.normal(1, 0.1, (n, 8, 1))
                         + f * rng.normal(0, 0.1, (n, 8, G.N))).astype(np.float32)
    far = E.realism((make(150, 3.0), make(150, 1.0)), (make(80, 3.0), make(80, 1.0)), "cpu", seeds=(0,))
    same = E.realism((make(150, 1.0), make(150, 1.0)), (make(80, 1.0), make(80, 1.0)), "cpu", seeds=(0,))
    assert far["auc"] > 0.95 and same["auc"] < 0.68 and far["n_test"] == 160


def test_memorising_shows_up():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(300, 8, G.N)).astype(np.float32)
    held = rng.normal(size=(300, 8, G.N)).astype(np.float32)
    copied = E.memorised(train[:100] + 1e-3, train, held)
    fresh = E.memorised(rng.normal(size=(100, 8, G.N)).astype(np.float32), train, held)
    assert copied["generated_nearer_than_1_percent_of_real"] == 1.0
    assert fresh["generated_nearer_than_1_percent_of_real"] < 0.1
