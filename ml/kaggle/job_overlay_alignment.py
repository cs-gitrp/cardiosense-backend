"""Kaggle CPU job (internet on): does the overlay the site draws lie on the printed trace, in millimetres of paper?

PRE-REGISTRATION (fixed before this ran; not to be moved afterwards)
===================================================================
The bar is the plan's, written on 14 Dec 2026, long before any of this was built - cardiosense-plan-v2.html,
section A6.1 ("Finished when"): **"Overlay aligned within 1 mm on the D0 test images"**. Nothing had measured it.

The images
  The benchmark's own D0 sample: 20 PTB-XL records drawn from **fold 10** - the test fold, never used to train or
  choose anything here - in all 10 image variants (cardiosense_ml.vision.bench.SAMPLE, SAMPLE_FOLDS, D0_VARIANTS):
  200 images. These are the same images the published digitisation SNR comes from, so the two numbers describe the
  same pages. D1 (Emory, 20 records x 4 variants) is measured too and reported beside it as context, with **no bar**:
  D0 images are rendered, D1 are real scans, and a reader deserves to see both. D2 (Akershus) is left out for
  a reason worth stating: its pages are 6x1 limb and chest sheets, and the site's reader offers 3x4, 6x2 and
  12x1 only, so those pages are refused before any overlay exists. There is nothing to measure there until
  that layout is read, which needs a real vendor file to check against.

The measure
  Every point of every polyline the site would draw, walked up and down the *printed page* (not the photograph: a
  keystoned or rotated image is handled by the same geometry the overlay itself was drawn with) until it meets ink.
  The distance is in millimetres of paper, from the digitiser's own px_per_mm. Window +-3 mm; beyond that the point
  is "no ink found" and is never scored as 0. See cardiosense_ml/vision/overlay_check.py for what the measure
  cannot see - above all that it is one-sided: a line drawn on the WRONG lead's trace also lands on ink and reads
  0 mm. Whether the right lead was read is the digitisation benchmark's per-lead SNR, not this.

The bar, exactly
  PASS: the median over D0 images of each image's own median distance is <= 1.0 mm.
  Reported with NO bar attached, so there is no second target to slide: the per-point median, the 95th percentile,
  the worst point, the share of points within 1 mm, the per-variant figures, how many images were refused before any
  overlay existed, and the share of points that found no ink.

What the instrument is worth
  It was calibrated against a page whose printed geometry is known exactly (ml/tests/test_overlay_check.py): an
  overlay put 0.5, 1.0 and 2.0 mm off the ink reads back 0.4, 0.9 and 1.9 mm. It reads 0.1 mm low at every distance
  because the printed line is about a quarter of a millimetre thick and its near edge is met first. So a result is
  not claimed to better than about +-0.2 mm, and 0.1 mm must not be read as better than 0.0.

If it fails
  Nothing in the overlay is tuned to these images - that would be fitting the drawing to the test. The number goes
  on the record, the geometry is fixed on its own merits, and the fix is measured on D1 as well as D0.

Not claimed
  This says nothing about a photograph taken with a phone (the camera coach's sets), and nothing about whether the
  reading itself is right. It is one question only: is the line drawn where the ink is.

Output /kaggle/working/overlay_alignment.json.
"""
# %% Setup
import glob
import json
import os
import signal
import sys
import time
from collections import Counter

T0 = time.time()
PER_IMAGE_S = 240
BAR_MM = 1.0
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py",
                                                             recursive=True)[0])))
import numpy as np  # noqa: E402

from cardiosense_ml.vision import bench, overlay_check, photo, tools  # noqa: E402

SMOKE = False   # set in the file, never the environment: Kaggle does not carry a launching shell's variables in
SOURCES = ("D0", "D1")
# every distance of every image, kept as a histogram so the per-point figures are real and the file stays small
EDGES = np.arange(0.0, overlay_check.WINDOW_MM + overlay_check.STEP_MM, overlay_check.STEP_MM)


def quantile_mm(counts, q: float) -> float | None:
    """The q-quantile of the pooled distances, to the nearest half-bin (0.025 mm)."""
    total = int(counts.sum())
    if not total:
        return None
    k = int(np.searchsorted(np.cumsum(counts), q * total))
    return round(float(EDGES[min(k, len(EDGES) - 2)] + overlay_check.STEP_MM / 2), 3)


base = bench.database_root()
items = []
for src in SOURCES:
    variants = bench.D0_VARIANTS if src == "D0" else bench.D1_VARIANTS
    recs = bench.sampled_records(base, src)
    items += bench.plan_items(base, src, recs[:2] if SMOKE else recs, variants[:1] if SMOKE else variants)
print(len(items), "images:", dict(Counter(i["source"] for i in items)), flush=True)
assert items, "the ECG-Image-Database is not attached"

# %% The digitiser, in its own environment, exactly as the site runs it
tool = tools.setup(tools.AHUS)
digitiser = photo.SubprocessDigitiser(tool.python, str(tool.root), timeout_s=PER_IMAGE_S)
print("digitiser ready", round((time.time() - T0) / 60, 1), "min", flush=True)


class _Timeout(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_Timeout()))


def one(item: dict) -> dict:
    """One image through the site's own flow, then the overlay measured against the ink of that same image."""
    path = next(iter(item["pages"].values()))
    row = {"key": item["key"], "source": item["source"], "variant": item["variant"],
           "fold": bench.ptbxl_fold(item["record"]), "split": bench.ptbxl_split(item["record"])}
    t0 = time.time()
    if not path or not os.path.exists(path):   # a missing file is not a refusal: say which it was
        return row | {"read": False, "refused": "no_image_file", "seconds": 0.0}
    signal.setitimer(signal.ITIMER_REAL, PER_IMAGE_S)
    try:
        page = photo.load_page(open(path, "rb").read())
        out = photo.digitise(digitiser, page, None)      # no layout hint: exactly what a visitor gets
        read = photo.read_page(page, out, None)
        a = overlay_check.alignment(page.rgb, read.image["leads"], out, page.width, page.height)
        row |= {"read": True, "refused": None,
                **{k: a[k] for k in ("points", "no_ink_found", "no_ink_share", "median_mm", "p95_mm", "worst_mm",
                                     "within_1mm", "px_per_mm_uploaded")},
                "per_lead_median_mm": {l: v["median_mm"] for l, v in a["leads"].items()},
                "hist": np.histogram(a["distances_mm"], bins=EDGES)[0].tolist()}
    except photo.PhotoError as e:                        # refused before any overlay existed: not a distance
        row |= {"read": False, "refused": e.code}
    except _Timeout:
        row |= {"read": False, "refused": "timed_out"}
    except Exception as e:
        row |= {"read": False, "refused": f"{type(e).__name__}: {e}"[:160]}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row["seconds"] = round(time.time() - t0, 1)
    return row


# %% Every image
rows = []
for i, item in enumerate(items):
    rows.append(one(item))
    if i % 10 == 0 or not rows[-1]["read"]:
        print(i, {k: rows[-1].get(k) for k in ("key", "read", "refused", "median_mm", "p95_mm", "seconds")},
              round((time.time() - T0) / 60, 1), "min", flush=True)


# %% The answer
def summarise(src: str) -> dict:
    mine = [r for r in rows if r["source"] == src]
    read = [r for r in mine if r["read"] and r["median_mm"] is not None]
    per_image = np.array([r["median_mm"] for r in read], float)
    pooled = np.sum([r["hist"] for r in read], axis=0) if read else np.zeros(len(EDGES) - 1, int)
    by_variant = {}
    for v in sorted({r["variant"] for r in mine}):
        got = [r["median_mm"] for r in read if r["variant"] == v]
        by_variant[v] = {"images": sum(1 for r in mine if r["variant"] == v), "read": len(got),
                         "median_of_image_medians_mm": round(float(np.median(got)), 3) if got else None}
    return {
        "images": len(mine),
        "read": len(read),
        "read_but_no_ink": sum(1 for r in mine if r["read"] and r["median_mm"] is None),
        "refused": {k: v for k, v in Counter(r["refused"] for r in mine if not r["read"]).most_common()},
        "points": int(pooled.sum()),
        "median_of_image_medians_mm": round(float(np.median(per_image)), 3) if per_image.size else None,
        "point_median_mm": quantile_mm(pooled, 0.5),
        "point_p95_mm": quantile_mm(pooled, 0.95),
        "images_within_1mm": round(float((per_image <= BAR_MM).mean()), 4) if per_image.size else None,
        "p95_of_image_p95_mm": round(float(np.median([r["p95_mm"] for r in read])), 3) if read else None,
        "worst_image_median_mm": round(float(per_image.max()), 3) if per_image.size else None,
        "points_within_1mm": round(float(np.mean([r["within_1mm"] for r in read])), 4) if read else None,
        "no_ink_share": round(float(np.mean([r["no_ink_share"] for r in read])), 4) if read else None,
        "by_variant": by_variant,
        "worst_images": [{k: r.get(k) for k in ("key", "variant", "median_mm", "p95_mm", "no_ink_share")}
                         for r in sorted(read, key=lambda r: -r["median_mm"])[:5]],
    }


from cardiosense_ml import results  # noqa: E402

d0, d1 = summarise("D0"), summarise("D1")
payload = results.stamp({
    "name": "overlay_alignment",
    "what": "Does the overlay the site draws lie on the printed trace? Distance from every drawn point to the "
            "nearest ink, in millimetres of paper. Bar fixed in the plan (A6.1, 14 Dec 2026) before measuring: "
            "within 1 mm on the D0 test images.",
    "measure": {
        "statistic": "the median over images of each image's own median distance, in mm of paper",
        "bar_mm": BAR_MM,
        "window_mm": overlay_check.WINDOW_MM,
        "instrument": "calibrated on a page of known geometry (ml/tests/test_overlay_check.py): 0.5/1.0/2.0 mm of "
                      "deliberate error read back as 0.4/0.9/1.9 mm. It reads ~0.1 mm low because printed ink is "
                      "about 0.25 mm thick, so nothing here is claimed to better than +-0.2 mm.",
        "one_sided": "A line drawn on the wrong lead's trace also lands on ink and reads 0 mm. Whether the right "
                     "lead was read is the digitisation benchmark's per-lead SNR, not this measurement.",
    },
    "source": "ECG-Image-Database D0 (PTB-XL renders, fold 10 only) and D1 (Emory scans), the benchmark's own sample",
    "digitiser": {"name": tool.name, "info": tool.info},
    "bar_on": "D0",
    "passes": bool(d0["median_of_image_medians_mm"] is not None
                   and d0["median_of_image_medians_mm"] <= BAR_MM),
    "D0": d0,
    "D1": d1,
    "not_claimed": "Nothing here is about a phone photograph (the camera coach's sets), and nothing about whether "
                   "the reading is right: only whether the line is drawn where the ink is.",
    "seconds": {"median": float(np.median([r["seconds"] for r in rows])),
                "total_min": round((time.time() - T0) / 60, 1)},
    "rows": rows,
})
json.dump(payload, open("/kaggle/working/overlay_alignment.json", "w"), indent=1)
print(json.dumps({"passes": payload["passes"], "D0": {k: d0[k] for k in
                  ("images", "read", "refused", "median_of_image_medians_mm", "point_median_mm",
                   "images_within_1mm", "points_within_1mm", "no_ink_share")},
                  "D1": {k: d1[k] for k in ("images", "read", "median_of_image_medians_mm", "points_within_1mm")}},
                 indent=1))
print("total", round((time.time() - T0) / 60), "min")
