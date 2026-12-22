"""Building and reading the map-neighbours bundle (cardiosense_ml/evidence/neighbours.py), on made-up arrays."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cardiosense_ml.evidence import neighbours as N
from cardiosense_ml.measure import LEADS
from cardiosense_ml.twin.beat import LENGTH, N_PRE, OUT_FS
from cardiosense_ml.twin.library import AMPS, BOUNDS, IVS, pack

MAP_IDS = [11, 22, 33, 44]      # what the map holds
BEAT_IDS = [11, 22, 44, 99]     # what has a measurable beat (99 is not on the map)


def _beats(tmp_path, rng):
    wave = rng.normal(0, 0.3, (len(BEAT_IDS), LENGTH, len(LEADS)))
    arrays = {
        "ecg_id": np.array(BEAT_IDS, np.int32), "wave": pack(wave),
        "amps": rng.normal(0, 0.5, (len(BEAT_IDS), len(AMPS), len(LEADS))).astype(np.float32),
        "intervals": np.array([[61.0, 150.0, 90.0, 390.0, 400.0, 31.0]] * len(BEAT_IDS), np.float32),
        "bounds": np.array([[-46.0, 0.0, 92.0, 390.0]] * len(BEAT_IDS), np.float32),
        "n_beats": np.array([9] * len(BEAT_IDS), np.int16),
        "age": np.array([62.0, np.nan, 40.0, 70.0], np.float32),
        "sex": np.array([0, 1, -1, 0], np.int8),
    }
    np.savez_compressed(tmp_path / "beats.npz", **arrays)
    (tmp_path / "records.json").write_text(json.dumps(
        [{"ecg_id": 11, "unusable": []}, {"ecg_id": 22, "unusable": ["V3", "aVL"]}, {"ecg_id": 44, "unusable": []}]))
    return arrays, wave


def _map(tmp_path):
    d = tmp_path / "map"
    d.mkdir()
    np.array(MAP_IDS, np.int32).tofile(d / "ecg_id_i32.bin")
    (d / "meta.json").write_text(json.dumps({"version": 1, "n": len(MAP_IDS)}))
    return d


@pytest.fixture
def built(tmp_path):
    rng = np.random.default_rng(0)
    src = tmp_path / "src"
    src.mkdir()
    arrays, wave = _beats(src, rng)
    out = tmp_path / "bundle"
    card = N.build(src / "beats.npz", src / "records.json", _map(tmp_path), out)
    return out, card, arrays, wave


def test_only_recordings_the_map_holds_are_kept(built):
    out, card, _, _ = built
    n = N.Neighbours(out)
    assert sorted(int(e) for e in n.a["ecg_id"]) == [11, 22, 44]  # 99 is not on the map
    assert 99 not in n and 33 not in n and 11 in n
    assert len(n) == 3 == card["bundle"]["n"]
    assert card["not_in_bundle"]["n"] == 1  # 33 is on the map with no beat


def test_the_card_claims_no_comparison_and_names_its_source(built):
    _, card, _, _ = built
    assert card["compared"] is False and "not a finding" in card["note"]
    assert card["licence"] == "CC BY 4.0" and "PTB-XL 1.0.3" in card["source"]
    b = card["bundle"]["beat"]
    assert b["samples"] == LENGTH and b["leads"] == list(LEADS) and b["step_uv"] == 2
    assert (b["fs"], b["t0_index"]) == (OUT_FS, N_PRE) and "QRS onset" in b["frame"]


def test_a_record_comes_back_as_it_went_in(built):
    out, _, arrays, wave = built
    n = N.Neighbours(out)
    r = n.record(11)
    assert r["ecg_id"] == 11 and r["age"] == 62 and r["sex"] == "m" and r["beats_averaged"] == 9
    assert r["leads"] == list(LEADS) and r["unusable"] == []
    assert (r["fs"], r["t0_index"]) == (OUT_FS, N_PRE)
    assert r["intervals"] == {k: v for k, v in zip(IVS, [61.0, 150.0, 90.0, 390.0, 400.0, 31.0])}
    assert r["bounds_ms"] == {k: v for k, v in zip(BOUNDS, [-46.0, 0.0, 92.0, 390.0])}
    got = np.array(r["wave_mv"]).T
    assert np.abs(got - wave[0]).max() <= 0.0015  # 2 uV steps plus rounding to 1 uV


def test_an_unreadable_lead_is_null_not_a_flat_line(built):
    out, _, _, _ = built
    r = N.Neighbours(out).record(22)
    assert set(r["unusable"]) == {"V3", "aVL"}
    for j, lead in enumerate(LEADS):
        assert (r["wave_mv"][j] is None) == (lead in ("V3", "aVL"))
    assert r["age"] is None  # NaN age is not reported as a number


def test_an_unknown_recording_raises(built):
    out, _, _, _ = built
    with pytest.raises(KeyError):
        N.Neighbours(out).record(33)


def test_a_bundle_that_does_not_match_its_card_is_refused(built):
    out, card, _, _ = built
    (out / card["bundle"]["file"]).write_bytes(b"not the bundle")
    with pytest.raises(RuntimeError, match="does not match"):
        N.Neighbours(out)
