"""The map, neighbours and familiarity (evidence/mapping.py) on synthetic embeddings."""
import json

import numpy as np
import pytest

from cardiosense_ml.evidence import mapping as M
from cardiosense_ml.evidence import stats


def test_int8_round_trip_is_within_half_a_step():
    z = np.random.default_rng(0).normal(size=(500, 8)).astype(np.float32) * [1, 2, 3, 4, 5, 6, 7, 8]
    scale, offset = M.fit_int8(z)
    q = M.quantise(z, scale, offset)
    assert q.dtype == np.int8 and q.min() >= -127 and q.max() <= 127
    assert np.all(np.abs(M.dequantise(q, scale, offset) - z) <= scale / 2 + 1e-5)


def test_pca_projects_onto_the_largest_directions():
    rng = np.random.default_rng(1)
    e = rng.normal(size=(400, 20)) * np.r_[10, 5, np.ones(18) * 0.1]
    pca = M.fit_pca(e, dims=2)
    assert pca["explained"] > 0.98
    z = M.project(e, pca)
    assert z.shape == (400, 2) and abs(z.mean()) < 1e-4


def test_knn_matches_brute_force_and_is_sorted():
    rng = np.random.default_rng(2)
    ref, qry = rng.normal(size=(300, 5)), rng.normal(size=(40, 5))
    d, i = M.knn(qry, ref, k=7, chunk=16)
    full = np.linalg.norm(qry[:, None] - ref[None], axis=2)
    assert np.array_equal(i, np.argsort(full, axis=1)[:, :7])
    assert np.allclose(d, np.sort(full, axis=1)[:, :7], atol=1e-4)
    assert np.all(np.diff(d, axis=1) >= 0)


def test_place_is_the_weighted_mean_and_sits_on_an_exact_match():
    coords = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    p = M.place(np.array([[1.0, 1.0, 1.0]]), np.array([[0, 1, 2]]), coords)
    assert np.allclose(p, [[1 / 3, 1 / 3, 0]])
    p = M.place(np.array([[0.0, 1.0, 1.0]]), np.array([[1, 0, 2]]), coords)
    assert np.allclose(p, [[1, 0, 0]], atol=1e-4)


def test_percentile_against_calibration_quantiles():
    calib = np.percentile(np.arange(1001), np.arange(101))
    assert M.percentile(np.array([0, 500, 1000, 5000]), calib).tolist() == [0, 50, 100, 100]


def test_familiarity_power_separates_far_probes_and_reports_n():
    rng = np.random.default_rng(3)
    clean, far = rng.normal(1, 0.1, 300), rng.normal(2, 0.1, 100)
    r = M.familiarity_power(far, clean, {"p99": float(np.percentile(clean, 99))}, n_boot=50)
    assert r["auc"] > 0.99 and r["n_probe"] == 100 and r["n_clean"] == 300
    assert r["auc_ci95"][0] <= r["auc"] <= r["auc_ci95"][1]
    same = M.familiarity_power(rng.normal(1, 0.1, 300), clean, {}, n_boot=50)
    assert 0.4 < same["auc"] < 0.6


def test_neighbour_agreement_on_clustered_labels():
    rng = np.random.default_rng(4)
    n_ref, n10 = 300, 60
    sup_ref = rng.integers(0, 3, n_ref)
    sup10 = rng.integers(0, 3, n10)
    ref = sup_ref[:, None] * 10 + rng.normal(size=(n_ref, 4))
    q = sup10[:, None] * 10 + rng.normal(size=(n10, 4))
    _, idx = M.knn(q, ref, 15)
    y_ref = np.eye(3, dtype=np.int8)[sup_ref]
    y10 = np.eye(3, dtype=np.int8)[sup10]
    a = M.neighbour_agreement(idx, y_ref, y10, sup10, sup_ref, sup10, ["A", "B", "C"])
    assert a["superclass_top1"]["agreement"] == 1.0 and a["superclass_top1"]["n"] == n10
    assert a["superclass_top1"]["shuffled_labels"] < 0.7
    assert a["dominant_in_nearest5"]["mean_share"] == 1.0
    assert a["knn_label_auc"]["macro_auc"] == 1.0
    for v in a["knn_label_auc"]["per_statement"].values():
        assert v["n"] == n10 and v["positives"] >= stats.TOO_FEW


def _records(n_per_fold=60, folds=10, seed=5):
    rng = np.random.default_rng(seed)
    fold = np.repeat(np.arange(1, folds + 1), n_per_fold)
    n = len(fold)
    sup = rng.integers(0, 5, n)
    emb = (np.eye(5)[sup] @ rng.normal(size=(5, 64)) * 5 + rng.normal(size=(n, 64))).astype(np.float32)
    y = np.eye(5, dtype=np.int8)[sup]
    rec = {"ecg_id": np.arange(1, n + 1), "fold": fold, "y": y, "dominant": sup.astype(np.int16),
           "superclass": sup.astype(np.int16), "age": rng.uniform(20, 95, n), "sex": rng.choice(["male", "female"], n)}
    return emb, rec


def _cheap_reducer(x):
    return x[:, :3].astype(np.float32), "first three PCA axes (test)"


def test_build_writes_small_consistent_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DIMS", 16)
    emb, rec = _records()
    probe = emb[rec["fold"] == 10] + np.random.default_rng(6).normal(0, 8, (60, 64)).astype(np.float32)
    meta = M.build(emb, rec, list("ABCDE"), {"A": "Alpha"}, tmp_path, probes={"damaged_noise": probe,
                   "external_x": probe[:30], "external_y": probe[30:]}, reducer=_cheap_reducer)
    on_disk = json.loads((tmp_path / "meta.json").read_text())
    assert on_disk["n"] == len(emb) and on_disk["k"] == 15
    q = np.frombuffer((tmp_path / "embeddings_int8.bin").read_bytes(), np.int8).reshape(len(emb), 16)
    c = np.frombuffer((tmp_path / "coords_f32.bin").read_bytes(), "<f4").reshape(len(emb), 3)
    assert np.abs(c).max() <= 1.0 + 1e-6
    # fold 10 sits where the website would put it: the weighted mean of its 15 nearest folds 1-9 points
    sc, off = np.array(meta["quantisation"]["scale"], np.float32), np.array(meta["quantisation"]["offset"], np.float32)
    z = M.dequantise(q, sc, off)
    lay = rec["fold"] <= 9
    d, i = M.knn(z[rec["fold"] == 10], z[lay], 15)
    assert np.allclose(M.place(d, i, c[lay]), c[rec["fold"] == 10], atol=1e-5)
    bits = np.frombuffer((tmp_path / "labels_bits_u8.bin").read_bytes(), np.uint8).reshape(len(emb), -1)
    assert np.array_equal(np.unpackbits(bits, axis=1, bitorder="little")[:, :5], rec["y"])
    fam = meta["familiarity"]
    assert len(fam["quantiles"]) == 101 and fam["n_calibration"] == 60
    assert set(fam["power"]) == {"damaged_noise", "external_x", "external_y", "external_all"}
    assert fam["power"]["damaged_noise"]["auc"] > 0.9 and fam["power"]["external_all"]["n_probe"] == 60
    assert meta["total_bytes"] == sum(f["bytes"] for f in meta["files"].values())
    for name, f in meta["files"].items():
        assert (tmp_path / name).stat().st_size == f["bytes"]
    assert meta["statements"][0] == {"code": "A", "name": "Alpha"}


def test_build_never_uses_fold_10_for_the_layout_or_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DIMS", 8)
    emb, rec = _records(seed=7)
    seen = {}

    def spy(x):
        seen["n"] = len(x)
        return _cheap_reducer(x)

    m1 = M.build(emb, rec, list("ABCDE"), {}, tmp_path / "a", reducer=spy)
    assert seen["n"] == int((rec["fold"] <= 9).sum())
    emb2 = emb.copy()
    emb2[rec["fold"] == 10] += 100  # moving fold 10 must not move anything fitted
    m2 = M.build(emb2, rec, list("ABCDE"), {}, tmp_path / "b", reducer=spy)
    assert m1["quantisation"] == m2["quantisation"]
    assert m1["familiarity"]["quantiles"] == m2["familiarity"]["quantiles"]


@pytest.mark.parametrize("k", [1, 15])
def test_familiarity_score_is_mean_of_k_distances(k):
    ref = np.array([[0.0], [1.0], [3.0]] * 6)
    s = M.familiarity_score(np.array([[0.0]]), ref, k=k)
    d = np.sort(np.abs(ref[:, 0]))[:k]
    assert s[0] == pytest.approx(d.mean())
