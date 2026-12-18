"""Where a new ECG lands on the map (evidence/place.py), checked against the evidence job's own numbers."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml.evidence import mapping as M
from cardiosense_ml.evidence.place import MapPlacer

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "results" / "evidence" / "map"
FOUNDER = ROOT / "registry" / "ptbxl71-combined-v1" / "ecgfounder.onnx"
SAMPLES = ROOT / "samples"


def _real(path: Path) -> bool:
    return path.exists() and not path.read_bytes()[:40].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(not (_real(MAP / "projection.npz") and _real(MAP / "embeddings_int8.bin")),
                                reason="map assets not checked out")


def _arr(name, dtype, cols=None):
    a = np.frombuffer((MAP / name).read_bytes(), np.dtype(dtype).newbyteorder("<"))
    return a.reshape(-1, cols) if cols else a


@pytest.fixture(scope="module")
def placer():
    return MapPlacer(MAP, FOUNDER)


@pytest.fixture(scope="module")
def job():
    return {"q": _arr("embeddings_int8.bin", "i1", 128), "coords": _arr("coords_f32.bin", "f4", 3),
            "ecg_id": _arr("ecg_id_i32.bin", "i4"), "fold": _arr("fold_u8.bin", "u1"),
            "meta": json.loads((MAP / "meta.json").read_text())}


def test_fold10_records_land_where_the_evidence_job_placed_them(placer, job):
    """The job placed every fold-10 record by the same rule; the served placement reproduces it from the stored
    int8 vectors (100 records, seed 0)."""
    f10 = np.flatnonzero(job["fold"] == 10)
    for j in np.random.default_rng(0).choice(f10, 100, replace=False):
        r = placer.place_quantised(job["q"][j:j + 1])
        assert np.allclose(r["position"], job["coords"][j], atol=1e-4), int(job["ecg_id"][j])


def test_familiarity_reproduces_the_published_fold10_median(placer, job):
    zq = M.dequantise(job["q"][job["fold"] == 10], placer.scale, placer.offset)
    pct = M.percentile(M.familiarity_score(zq, placer.z_ref), placer.quantiles)
    fam = job["meta"]["familiarity"]
    assert round(float(np.median(pct)), 4) == pytest.approx(fam["fold10"]["median_percentile"], abs=1e-3)
    assert len(placer.z_ref) == int((job["fold"] <= 8).sum()) and len(placer.z_lay) == int((job["fold"] <= 9).sum())


def test_neighbours_are_folds_1_to_9_nearest_first_with_their_labels(placer, job):
    j = int(np.flatnonzero(job["fold"] == 10)[0])
    r = placer.place_quantised(job["q"][j:j + 1])
    nb = r["neighbours"]
    assert len(nb) == r["k"] == 15 and r["glow"] == 5
    assert all(n["fold"] <= 9 for n in nb) and int(job["ecg_id"][j]) not in [n["ecg_id"] for n in nb]
    d = [n["distance"] for n in nb]
    assert d == sorted(d) and d[0] > 0
    codes = {s["code"] for s in job["meta"]["statements"]}
    for n in nb:
        assert set(n["labels"]) <= codes
        assert n["dominant"] is None or n["dominant"] in n["labels"]
        assert n["superclass"] in (None, *job["meta"]["superclasses"])
    fam = r["familiarity"]
    assert 0 <= fam["percentile"] <= 100 and fam["unfamiliar"] == (fam["percentile"] > 99)
    json.dumps(r)


def test_a_far_point_is_unfamiliar_and_still_placed_inside_the_map(placer):
    r = placer.place_quantised(np.full((1, 128), 127, np.int8))
    assert r["familiarity"]["unfamiliar"] and r["familiarity"]["percentile"] == 100
    assert all(-1.001 <= v <= 1.001 for v in r["position"])  # a weighted mean of map points


def test_a_corrupted_asset_is_refused(tmp_path):
    bad = tmp_path / "map"
    shutil.copytree(MAP, bad)
    b = bytearray((bad / "coords_f32.bin").read_bytes())
    b[0] ^= 1
    (bad / "coords_f32.bin").write_bytes(bytes(b))
    with pytest.raises(RuntimeError, match="coords_f32.bin"):
        MapPlacer(bad, FOUNDER)


@pytest.mark.skipif(not _real(FOUNDER), reason="ECGFounder (git LFS) not checked out")
def test_demo_ecgs_embed_exactly_as_in_the_evidence_job(placer, job):
    """The served embedding of each demo ECG (PTB-XL fold 10, 500 Hz) gives the job's int8 vector and position."""
    from cardiosense_ml.io.readers import read_ecg

    names = [s["name"] for s in json.loads((SAMPLES / "index.json").read_text())]
    for name in names:
        h = SAMPLES / f"{name}.hea"
        ecg = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
        j = int(np.flatnonzero(job["ecg_id"] == int(name[5:10]))[0])
        assert job["fold"][j] == 10
        q = placer.quantised(placer.embed(ecg))
        assert np.abs(q.astype(int) - job["q"][j]).max() <= 1, name
        r = placer(ecg)
        assert np.allclose(r["position"], job["coords"][j], atol=1e-3), name
