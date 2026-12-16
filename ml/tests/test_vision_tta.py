"""Paper 1 pilot augmentation: deterministic, mild, copies kept together, shards cover every image once."""
from __future__ import annotations

import io

import numpy as np
import pytest

from cardiosense_ml.vision import bench, tta


def _png(w=400, h=300) -> bytes:
    from PIL import Image

    a = np.full((h, w, 3), 255, np.uint8)
    a[::10] = (240, 160, 160)  # grid
    a[h // 2 - 1: h // 2 + 1] = 0  # a trace
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return buf.getvalue()


def test_params_are_deterministic_mild_and_copy0_is_the_original():
    assert tta.params("D0_000022_04", 0) == {}
    p = tta.params("D0_000022_04", 1)
    assert p == tta.params("D0_000022_04", 1) and p != tta.params("D0_000022_04", 2)
    assert abs(p["rotate_deg"]) <= 1.5 and 0.93 <= p["scale"] <= 1.07 and 75 <= p["jpeg_quality"] <= 92
    assert 0.9 <= p["brightness"] <= 1.1 and 0.9 <= p["contrast"] <= 1.1 and 0 <= p["blur_px"] <= 0.8


def test_augment_keeps_the_page_readable():
    from PIL import Image

    p = tta.params("D0_000001_06", 3)
    out = Image.open(io.BytesIO(tta.augment_bytes(_png(), p)))
    assert out.format == "JPEG" and out.size == (round(400 * p["scale"]), round(300 * p["scale"]))
    assert tta.augment_bytes(_png(), p) == tta.augment_bytes(_png(), p)


def test_copy_keys_round_trip():
    assert tta.parse_copy_key(tta.copy_key("D0_000022_06", 3)) == ("D0_000022_06", 3)
    with pytest.raises(ValueError):
        tta.parse_copy_key("D0_000022_06")


def test_items_keep_copies_together_and_shards_cover_each_image_once(tmp_path, monkeypatch):
    for i in range(1, 8):
        rec = f"D0_{i:06d}"
        (tmp_path / "D0" / rec).mkdir(parents=True)
        for v in tta.VARIANTS:
            if not (i == 2 and v == "06"):
                (tmp_path / "D0" / rec / f"{rec}_{v}.png").write_bytes(_png())
    folds = {f"D0_{i:06d}": (10 if i % 2 else 9 if i != 4 else 3) for i in range(1, 8)}
    monkeypatch.setattr(bench, "PTBXL_FOLDS", folds)
    recs = tta.records(str(tmp_path))
    assert recs == ["D0_000001", "D0_000003", "D0_000005", "D0_000007", "D0_000002", "D0_000006"]  # fold 10 first
    every = tta.items(str(tmp_path), tmp_path / "aug")
    assert len(every) == (2 * 6 - 1) * tta.COPIES  # D0_000002_06 is missing
    assert [it["copy"] for it in every[:4]] == [0, 1, 2, 3] and len({it["record"] for it in every[:4]}) == 1
    assert every[0]["pages"][""].endswith("_04.png") and every[1]["pages"][""].endswith("_t1.jpg")
    sharded = [it["key"] for s in range(tta.SHARDS) for it in tta.items(str(tmp_path), tmp_path / "aug", s)]
    assert sorted(sharded) == sorted(it["key"] for it in every)
