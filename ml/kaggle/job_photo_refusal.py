"""Kaggle CPU job (internet on): how often the photo reader refuses an ordinary photograph that is not an ECG.

PRE-REGISTRATION
================
The bar is not invented here. It was fixed in the plan (cardiosense-plan-v2.html, section A6.1, written long before
this job): **"Non-ECG images are refused at least 99% of the time on a set of 200 ordinary photos."** The cut-offs
being measured were themselves fixed earlier still (cardiosense_ml/vision/photo.py: MIN_ROWS, MIN_ROW_WIDTH,
MAX_LAYOUT_COST, MIN_LEADS_READ) and are not touched by this job. `/v1/image/model` has been telling visitors that
these cut-offs are "provisional: not yet checked against a set of ordinary non-ECG photographs, so how often an
everyday picture is wrongly accepted is not known". This is that check.

What is measured
  200 photographs drawn with seed 42 from COCO 2017 val (Kaggle `xthink/coco-2017-val-images`): everyday pictures of
  people, animals, food, streets and rooms - the kind of thing someone uploads by mistake. Each goes through the same
  pinned digitiser the site uses (Open-ECG-Digitizer 345f44e, served settings) and then through
  `photo.check_page` + `photo.read_page`, which are the site's actual refusal rules, with no layout hint - a person
  uploading their lunch does not pick a layout.

Counted
  - REFUSED: any of `not_ecg`, `layout_unknown`, `unreadable`, or the digitiser failing outright. From the person's
    side all four mean "this was not read as an ECG", which is what the bar is about.
  - ACCEPTED: a photograph that came back as a reading. Each one is listed by name so it can be looked at.
  - Which code did the refusing, reported but not a target. `not_ecg` is the honest message for a photo of a dog;
    `layout_unknown` tells them to "pick the layout that matches your printout", which is wrong and confusing for a
    picture that has no printout. A high share of `layout_unknown` would be a finding about the wording even if the
    bar passes.

Decided in advance
  - Pass: at least 198 of 200 refused (99%).
  - If it fails, the cut-offs are NOT tuned to make it pass on this set - that would be fitting the rule to the test.
    The number goes on the record and into `/v1/image/model`, and any change to the rules is measured on a fresh draw.
  - Either way `/v1/image/model`'s "provisional" wording is replaced by the measured number, because "not known" will
    no longer be true.

Not claimed
  Everyday photographs are not an adversary. This says nothing about a picture chosen to look like an ECG - lined
  paper, a barcode, a seismograph - and the result must not be read as "the reader cannot be fooled".

Output /kaggle/working/photo_refusal.json: the counts, the per-code breakdown, every accepted picture's name, and the
seconds each took.
"""
# %% Setup
import glob
import json
import os
import signal
import sys
import time

T0 = time.time()
N_PHOTOS = 200
SEED = 42
PER_PICTURE_S = 180        # the coach learned this the hard way: one picture must never hold the whole job
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py",
                                                             recursive=True)[0])))
import numpy as np  # noqa: E402

from cardiosense_ml.vision import photo, tools  # noqa: E402

# Set here, not in the environment: Kaggle does not carry the launching shell's environment into a kernel, so an
# env-var smoke flag silently runs the full set (it did, on 24 Dec: a kernel named "-smoke" ran all 200).
SMOKE = False
if SMOKE:
    N_PHOTOS = 6

# %% The pictures
roots = [p for p in glob.glob("/kaggle/input/*/**/", recursive=True) if "coco" in p.lower()]
names: list[str] = []
for r in roots:
    names += sorted(glob.glob(os.path.join(r, "*.jpg")))
    if names:
        break
if not names:
    names = sorted(glob.glob("/kaggle/input/**/*.jpg", recursive=True))
print("ordinary photographs found:", len(names))
if len(names) < N_PHOTOS:
    raise SystemExit(f"only {len(names)} photographs: attach the COCO val images dataset")
rng = np.random.default_rng(SEED)
chosen = [names[i] for i in sorted(rng.choice(len(names), N_PHOTOS, replace=False).tolist())]
print("drawn", len(chosen), "with seed", SEED)

# %% The digitiser, in its own environment, exactly as the site runs it
spec = tools.AHUS
tool = tools.setup(spec)
digitiser = photo.SubprocessDigitiser(tool.python, str(tool.root), timeout_s=PER_PICTURE_S)
print("digitiser ready at", tool.root, round((time.time() - T0) / 60, 1), "min")


class _Timeout(Exception):
    pass


def _ring(signum, frame):
    raise _Timeout()


# %% Every picture through the site's own refusal rules
rows = []
signal.signal(signal.SIGALRM, _ring)
for i, path in enumerate(chosen):
    t0 = time.time()
    row = {"name": os.path.basename(path)}
    signal.setitimer(signal.ITIMER_REAL, PER_PICTURE_S)
    try:
        page = photo.load_page(open(path, "rb").read())   # exactly the API's own flow (api/main.py read_image)
        out = photo.digitise(digitiser, page, None)
        photo.read_page(page, out, None)                  # not_ecg, layout_unknown, unreadable
        row |= {"refused": False, "code": None}
    except photo.PhotoError as e:
        row |= {"refused": True, "code": e.code}
    except _Timeout:
        row |= {"refused": True, "code": "timed_out"}
    except Exception as e:  # the digitiser failing on a photo of a cat is still a refusal to the person
        row |= {"refused": True, "code": "digitiser_failed", "detail": f"{type(e).__name__}: {e}"[:160]}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row["seconds"] = round(time.time() - t0, 1)
    rows.append(row)
    if i % 10 == 0 or not row["refused"]:
        print(i, row, round((time.time() - T0) / 60, 1), "min", flush=True)

# %% The answer
from collections import Counter  # noqa: E402

from cardiosense_ml import results  # noqa: E402

refused = [r for r in rows if r["refused"]]
accepted = [r for r in rows if not r["refused"]]
payload = results.stamp({
    "name": "photo_refusal",
    "what": "How often the photo reader refuses an ordinary photograph that is not an ECG. Bar fixed in the plan "
            "(A6.1) before this was measured: at least 99% of 200.",
    "source": "COCO 2017 val images (Kaggle xthink/coco-2017-val-images), drawn with seed 42",
    "digitiser": {"name": tool.name, "info": tool.info},
    "cut_offs": {"MIN_ROWS": photo.MIN_ROWS, "MIN_ROW_WIDTH": photo.MIN_ROW_WIDTH,
                 "MAX_LAYOUT_COST": photo.MAX_LAYOUT_COST, "MIN_LEADS_READ": photo.MIN_LEADS_READ},
    "n": len(rows),
    "refused": len(refused),
    "share_refused": round(len(refused) / len(rows), 4),
    "bar": 0.99,
    "passes": bool(len(refused) / len(rows) >= 0.99),
    "by_code": dict(Counter(r["code"] for r in refused).most_common()),
    "accepted": [{"name": r["name"], "seconds": r["seconds"]} for r in accepted],
    "seconds": {"median": float(np.median([r["seconds"] for r in rows])),
                "max": float(np.max([r["seconds"] for r in rows]))},
    "not_claimed": "Everyday photographs are not an adversary: this says nothing about a picture chosen to look like "
                   "an ECG (lined paper, a barcode, a seismograph).",
    "rows": rows,
})
json.dump(payload, open("/kaggle/working/photo_refusal.json", "w"), indent=1)
print(json.dumps({k: payload[k] for k in ("n", "refused", "share_refused", "bar", "passes", "by_code")}, indent=1))
print("accepted:", [r["name"] for r in accepted])
print("total", round((time.time() - T0) / 60), "min")
