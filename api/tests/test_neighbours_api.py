"""GET /v1/neighbours/{ecg_id} and /v1/neighbours/model: the beat of one recording the map put near a reading.

Checks the endpoint against the shipped bundle, that every neighbour a real reading names can actually be opened, that
the beat it serves is the same one the twin library holds for that recording, and that nothing is compared or marked.
Skipped where the git LFS files are not checked out.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main, neighbours

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "ml" / "registry"
MAP = ROOT / "ml" / "results" / "evidence" / "map"
BUNDLE = REG / "map-neighbours-v1"


def _real(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(
    not all(_real(p) for p in (BUNDLE / "neighbours.npz", MAP / "projection.npz")),
    reason="the neighbours bundle or the map (git LFS) is not checked out")


@pytest.fixture(scope="module")
def client():
    neighbours._load.cache_clear()
    neighbours._labels.cache_clear()
    yield TestClient(main.app)
    neighbours._load.cache_clear()
    neighbours._labels.cache_clear()


@pytest.fixture(scope="module")
def card():
    return json.loads((BUNDLE / "card.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def some_id():
    """An ecg_id the bundle holds."""
    return int(neighbours.bundle().a["ecg_id"][0])


# ------------------------------------------------------------------------------------------------ the card
def test_card_is_served_and_says_nothing_is_compared(client, card):
    r = client.get("/v1/neighbours/model")
    assert r.status_code == 200, r.text
    got = r.json()
    assert got == card
    assert got["compared"] is False and "not a finding" in got["note"]
    assert "CC BY 4.0" in got["licence"] and "PTB-XL" in got["source"]
    assert got["bundle"]["n"] == len(neighbours.bundle())
    assert (got["bundle"]["beat"]["fs"], got["bundle"]["beat"]["t0_index"]) == (250, 100)
    assert "QRS onset" in got["bundle"]["beat"]["frame"]


def test_the_bundle_matches_its_own_sha256(card):
    import hashlib

    assert hashlib.sha256((BUNDLE / card["bundle"]["file"]).read_bytes()).hexdigest() == card["bundle"]["sha256"]


# ------------------------------------------------------------------------------------------------ one neighbour
def test_one_neighbour_has_a_beat_measurements_and_labels(client, some_id):
    r = client.get(f"/v1/neighbours/{some_id}")
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["ecg_id"] == some_id and g["beats_averaged"] >= 1
    assert g["leads"] == ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    assert len(g["wave_mv"]) == 12
    good = [w for w in g["wave_mv"] if w is not None]
    assert good and all(len(w) == 280 for w in good)
    # the frame a page draws in must be stated, not assumed: 250 Hz, QRS onset at sample 100
    from cardiosense_ml.twin.beat import LENGTH, N_PRE, OUT_FS

    assert (g["fs"], g["t0_index"]) == (OUT_FS, N_PRE) == (250, 100) and len(good[0]) == LENGTH
    assert all(abs(v) < 20 for w in good for v in w)  # mV, not uV or raw counts
    assert set(g["intervals"]) == {"heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms", "axis_deg"}
    assert 20 <= g["intervals"]["heart_rate_bpm"] <= 300
    assert g["sex"] in ("m", "f", None) and (g["age"] is None or 0 <= g["age"] <= 90)
    assert g["labels"]["about"].startswith("What cardiologists wrote")
    assert 1 <= g["labels"]["fold"] <= 10
    assert "not matched to you" in g["note"] and "not a finding" in g["note"]


def test_an_unknown_recording_is_a_plain_404(client):
    r = client.get("/v1/neighbours/99999999")
    assert r.status_code == 404
    assert "average beat" in r.json()["error"]


def test_a_recording_with_no_beat_is_404_not_a_crash(client):
    ids = set(int(e) for e in np.fromfile(MAP / "ecg_id_i32.bin", np.int32))
    no_beat = sorted(ids - set(int(e) for e in neighbours.bundle().a["ecg_id"]))
    assert no_beat, "the bundle should not hold every map recording"
    assert client.get(f"/v1/neighbours/{no_beat[0]}").status_code == 404


def test_a_bad_number_is_refused(client):
    assert client.get("/v1/neighbours/not-a-number").status_code == 422
    assert client.get("/v1/neighbours/-1").status_code == 404


# ------------------------------------------------------------------------------------------------ it is the map's
def test_every_recording_the_map_can_name_is_in_the_bundle_or_404s(client):
    """A reading only ever names map ids, so the two sets must line up exactly."""
    ids = set(int(e) for e in np.fromfile(MAP / "ecg_id_i32.bin", np.int32))
    held = set(int(e) for e in neighbours.bundle().a["ecg_id"])
    assert held <= ids, "the bundle holds recordings the map does not"
    card = json.loads((BUNDLE / "card.json").read_text(encoding="utf-8"))
    assert card["not_in_bundle"]["n"] == len(ids) - len(held)


def test_labels_are_the_cardiologists_own(client):
    """The statements served for a recording are exactly the map's stored labels for it."""
    meta = json.loads((MAP / "meta.json").read_text(encoding="utf-8"))
    codes = [s["code"] for s in meta["statements"]]
    ids = np.fromfile(MAP / "ecg_id_i32.bin", np.int32)
    bits = np.unpackbits(np.fromfile(MAP / "labels_bits_u8.bin", np.uint8).reshape(len(ids), -1), axis=1,
                         bitorder="little")[:, :len(codes)].astype(bool)
    held = neighbours.bundle().a["ecg_id"]
    checked = 0
    for e in [int(x) for x in held[:: max(1, len(held) // 25)]][:25]:
        i = int(np.flatnonzero(ids == e)[0])
        want = [c for c, on in zip(codes, bits[i]) if on]
        got = [s["code"] for s in client.get(f"/v1/neighbours/{e}").json()["labels"]["statements"]]
        assert got == want, e
        checked += 1
    assert checked >= 20


def test_the_beat_is_the_same_one_the_twin_library_holds():
    """A recording in both bundles must give identical samples: a neighbour and a twin are drawn from one measurement."""
    lib = REG / "normal-twin-v1" / "library.npz"
    if not _real(lib):
        pytest.skip("the twin library (git LFS) is not checked out")
    import io

    from cardiosense_ml.twin.library import unpack

    a = dict(np.load(io.BytesIO(lib.read_bytes())))
    n = neighbours.bundle()
    checked = 0
    for e in [int(x) for x in a["ecg_id"][:: max(1, len(a["ecg_id"]) // 15)]][:15]:
        if e not in n:
            continue
        row = int(np.flatnonzero(a["ecg_id"] == e)[0])
        want = unpack(a["wave"][row])
        got = n.record(e)
        for j, w in enumerate(got["wave_mv"]):
            if w is not None:
                assert np.nanmax(np.abs(np.array(w) - want[:, j])) <= 1e-3, (e, j)
        checked += 1
    assert checked >= 10


# ------------------------------------------------------------------------------------------------ switched off
def test_without_a_bundle_the_endpoint_says_so_and_nothing_else_breaks(tmp_path):
    old = neighbours.NEIGHBOURS_DIR
    neighbours.NEIGHBOURS_DIR = tmp_path / "gone"
    neighbours._load.cache_clear()
    try:
        c = TestClient(main.app)
        for url in ("/v1/neighbours/model", "/v1/neighbours/1"):
            r = c.get(url)
            assert r.status_code == 503 and "not available" in r.json()["error"]
        assert c.get("/health").status_code == 200
    finally:
        neighbours.NEIGHBOURS_DIR = old
        neighbours._load.cache_clear()


def test_a_corrupted_bundle_is_refused_not_served(tmp_path, card):
    (tmp_path / "card.json").write_text(json.dumps(card), encoding="utf-8")
    (tmp_path / card["bundle"]["file"]).write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    old = neighbours.NEIGHBOURS_DIR
    neighbours.NEIGHBOURS_DIR = tmp_path
    neighbours._load.cache_clear()
    try:
        assert neighbours.bundle() is None
        assert TestClient(main.app).get("/v1/neighbours/model").status_code == 503
    finally:
        neighbours.NEIGHBOURS_DIR = old
        neighbours._load.cache_clear()


# ------------------------------------------------------------------------------------------------ in a reading
def test_a_reading_says_which_neighbours_can_be_opened():
    """A few map recordings have no beat, so the map block marks the ones the website may offer."""
    held = neighbours.bundle()
    ids = set(int(e) for e in np.fromfile(MAP / "ecg_id_i32.bin", np.int32))
    no_beat = sorted(ids - set(int(e) for e in held.a["ecg_id"]))
    good = int(held.a["ecg_id"][0])
    m = main._openable({"neighbours": [{"ecg_id": good}, {"ecg_id": no_beat[0]}]})
    assert [n["can_open"] for n in m["neighbours"]] == [True, False]


def test_without_the_bundle_a_reading_claims_nothing(tmp_path):
    old = neighbours.NEIGHBOURS_DIR
    neighbours.NEIGHBOURS_DIR = tmp_path / "gone"
    neighbours._load.cache_clear()
    try:
        m = main._openable({"neighbours": [{"ecg_id": 1}]})
        assert "can_open" not in m["neighbours"][0]
    finally:
        neighbours.NEIGHBOURS_DIR = old
        neighbours._load.cache_clear()
