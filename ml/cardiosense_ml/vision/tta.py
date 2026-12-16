"""Paper 1 pilot, arm 4: digitisation doubt from test-time augmentation of the ECG image.

Pre-registered 16 Dec 2026, before any augmented image was digitised (`plans/paper1-pilot-protocol.md`, dated note).
Seeds were ruled out as the doubt source the same day (FINDINGS: 23 of 40 images identical across 3 seeds).

Sample (fixed now):
- PhysioNet ECG-Image-Database D0, every record in PTB-XL fold 10 (reporting) and fold 9 (any choice, e.g. the
  recalibration of arm 1), variants 04 (colour scan) and 06 (phone photo of the printout).
- Each image is digitised K = 4 times with Open-ECG-Digitizer, seed 42: the original (copy 0) and three augmented
  copies (1-3). The original's reading is the product's reading; the copies only measure doubt.

Augmentation (fixed now; mild, label-preserving, what a second scan or photo of the same page could differ by), drawn
per copy from numpy default_rng(crc32 of "<image key>/<copy>"), applied in this order:
rotation uniform +-1.5 degrees (white fill), scale uniform 0.93-1.07, brightness and contrast each uniform 0.90-1.10,
Gaussian blur radius uniform 0-0.8 px, saved as JPEG at quality uniform 75-92.

Arms, computed afterwards on the readings of the served product (`diagnose.Registry` over the served bundles, which
routes each digitised signal to the bundle that can read it), per (image, statement), the call being the original's
(p >= the statement's cut-off) and the risk its error against the PTB-XL label:
1. classifier confidence: distance |logit p - logit cut-off| of the original's p after one temperature fitted on the
   fold-9 originals (larger = more confident);
2. ensemble disagreement: SD of the member probabilities on the original;
3. quality gate verdict on the digitised original (good < usable < unreadable);
4. digitisation doubt: SD of logit p across the K readings; an image any copy of which gave no reading counts as
   most doubtful;
5. arms 1 and 4 combined: mean of their within-set ranks (no fitting).
Primary measure: AURC, macro over statements with at least one positive, D0 fold 10, both variants pooled; paired
bootstrap by record (2000 resamples) of arm 4 (or 5) minus arm 1. Go/no-go exactly as the protocol states; the D1/D2
signal-level check is a later job, run only if fold 10 says go.
"""
from __future__ import annotations

import io
import zlib
from pathlib import Path

import numpy as np

from . import bench

VARIANTS = ("04", "06")
COPIES = 4  # copy 0 = the original image
FOLDS = (10, 9)
SHARDS = 5
ROTATE_DEG = 1.5
SCALE = (0.93, 1.07)
BRIGHTNESS = CONTRAST = (0.90, 1.10)
BLUR_PX = (0.0, 0.8)
JPEG_QUALITY = (75, 92)


def copy_key(key: str, copy: int) -> str:
    return f"{key}_t{copy}"


def parse_copy_key(k: str) -> tuple[str, int]:
    base, _, c = k.rpartition("_t")
    if not base or not c.isdigit():
        raise ValueError(f"not a copy key: {k!r}")
    return base, int(c)


def params(key: str, copy: int) -> dict:
    """The augmentation of one copy; deterministic in (key, copy). Copy 0 is the original (no parameters)."""
    if copy == 0:
        return {}
    rng = np.random.default_rng(zlib.crc32(f"{key}/{copy}".encode()))
    return {"rotate_deg": float(rng.uniform(-ROTATE_DEG, ROTATE_DEG)), "scale": float(rng.uniform(*SCALE)),
            "brightness": float(rng.uniform(*BRIGHTNESS)), "contrast": float(rng.uniform(*CONTRAST)),
            "blur_px": float(rng.uniform(*BLUR_PX)), "jpeg_quality": int(rng.integers(JPEG_QUALITY[0],
                                                                                         JPEG_QUALITY[1] + 1))}


def augment_bytes(image: bytes, p: dict) -> bytes:
    """Apply params(...) to an image file's bytes; returns JPEG bytes."""
    from PIL import Image, ImageEnhance, ImageFilter

    im = Image.open(io.BytesIO(image)).convert("RGB")
    im = im.rotate(p["rotate_deg"], resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    w, h = im.size
    im = im.resize((max(1, round(w * p["scale"])), max(1, round(h * p["scale"]))), Image.BICUBIC)
    im = ImageEnhance.Brightness(im).enhance(p["brightness"])
    im = ImageEnhance.Contrast(im).enhance(p["contrast"])
    if p["blur_px"] > 0:
        im = im.filter(ImageFilter.GaussianBlur(p["blur_px"]))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=p["jpeg_quality"])
    return buf.getvalue()


def records(base: str) -> list[str]:
    """Fold-10 records first (the reporting fold), then fold 9; sorted within each."""
    return [r for f in FOLDS for r in bench.sample_records(base, "D0", None, folds=(f,))]


def items(base: str, aug_dir: str | Path, shard: int | None = None) -> list[dict]:
    """Bench items for every copy, the K copies of an image kept together. shard: every SHARDS-th image from shard.

    Augmented copies are written to aug_dir on first use. An image missing from the database gives no items.
    """
    aug_dir = Path(aug_dir)
    aug_dir.mkdir(parents=True, exist_ok=True)
    originals = [it for it in bench.plan_items(base, "D0", records(base), VARIANTS) if it["pages"][""]]
    if shard is not None:
        originals = originals[shard::SHARDS]
    out = []
    for it in originals:
        src = it["pages"][""]
        for c in range(COPIES):
            k = copy_key(it["key"], c)
            path = src
            if c:
                path = str(aug_dir / f"{k}.jpg")
                if not Path(path).exists():
                    Path(path).write_bytes(augment_bytes(Path(src).read_bytes(), params(it["key"], c)))
            out.append({**it, "key": k, "copy": c, "pages": {"": path}})
    return out
