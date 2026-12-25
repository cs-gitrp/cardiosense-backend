"""Kaggle CPU job (internet on): the words an ordinary photograph is refused with - and the same refusal rate again,
on pictures the wording change has never seen.

WHY THIS RUNS AT ALL
====================
The first run of this job (24 Dec 2026, commit 5d9cd2c, ml/results/photo_refusal.json) passed its bar: 200 of 200
everyday photographs were refused, none accepted. Its own pre-registration said what to watch for anyway:

    "`not_ecg` is the honest message for a photo of a dog; `layout_unknown` tells them to 'pick the layout that
     matches your printout', which is wrong and confusing for a picture that has no printout. A high share of
     `layout_unknown` would be a finding about the wording even if the bar passes."

That is what happened: 34 photographs got `layout_unknown` and 5 got `unreadable`, so 39 of 200 (19.5%) were told, in
effect, that their picture held an ECG whose layout needed choosing. Someone photographing their lunch was told to
pick a layout. The rate was right; the words were wrong.

WHAT CHANGED IN THE CODE
========================
One thing, and it moves no cut-off: `photo.labels_found(out)` asks whether the digitiser read any lead labels off the
page (I, aVR, V3...). It tests `n_detected > LABELS_SEEN`, which is the **same evidence the `not_ecg` rule already
tested** - that rule's inline `2` is now the named constant, with the same value. A page with no lead labels is never
told its picture holds an ECG; it is told we could not read it as an ECG printout, and offered the layout picker in
case it really is one. A page whose labels were read keeps the old wording, because there it is true.

Which pictures are refused, and under which code, therefore cannot have changed. This job proves that rather than
asserting it.

PRE-REGISTRATION (fixed before this ran, and not to be moved afterwards)
========================================================================
Two draws from COCO 2017 val, the same everyday pictures as before - people, animals, food, streets, rooms.

  A. SEED 42, the same 200 photographs as 24 Dec. A regression check, not a second chance.
     PASS: every one of the 200 gets exactly the code it got on 24 Dec (the map is embedded below, from the stored
     result). One single difference fails this job, because a words-only change must change no refusal.
     Also reported: how many of the 39 now get wording that does not claim their picture holds an ECG. By the code
     above that must be all 39, unless the digitiser read lead labels off one of them - which would be a finding
     about those pictures, not a bug, and is listed by name.

  B. SEED 7, 200 photographs this wording has never been measured on. The real test.
     PASS (refusals): at least 99% refused - the bar from plan A6.1, unchanged, on a fresh draw.
     PASS (wording): at most 1% of them (2 of 200) are told their picture holds an ECG.

  Both bars must pass for `passes` to be true. If the wording bar fails because lead labels were genuinely read off a
  photograph, that is reported as exactly that and the wording is NOT softened further to make the number look
  better: a person holding a real printout must still be told plainly that the layout can be picked.

  No cut-off is touched by this job either way (MIN_ROWS, MIN_ROW_WIDTH, MAX_LAYOUT_COST, MIN_LEADS_READ, LABELS_SEEN
  are read out and stamped into the result).

HOW "TOLD ITS PICTURE HOLDS AN ECG" IS DECIDED
  Mechanically, on the message the person would actually read: it claims an ECG if it contains "ECG traces" or "the
  traces from this photo". Both phrases assert the picture has traces in it. The same test is in
  ml/tests/test_vision_photo.py, so the rule cannot drift from the one the tests pin.

NOT CLAIMED
  Everyday photographs are not an adversary. This says nothing about a picture chosen to look like an ECG - lined
  paper, a barcode, a seismograph - and the result must not be read as "the reader cannot be fooled". Nor does it say
  the wording is kind to a person whose real printout is refused; that needs real printouts, which is the digitisation
  benchmark's job, not this one.

Output /kaggle/working/photo_refusal.json: draw B at the top level (the live record, same keys as before), draw A
under "earlier_draw", and the per-picture rows of both.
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
N_PHOTOS = 200
SEEDS = {"fresh": 7, "earlier": 42}
PER_PICTURE_S = 180        # the coach learned this the hard way: one picture must never hold the whole job
REFUSAL_BAR = 0.99         # plan A6.1, fixed long before any of this was measured
WORDING_BAR = 0.01         # fixed above, before this ran
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py",
                                                             recursive=True)[0])))
import numpy as np  # noqa: E402

from cardiosense_ml.vision import photo, tools  # noqa: E402

# Set here, not in the environment: Kaggle does not carry the launching shell's environment into a kernel, so an
# env-var smoke flag silently runs the full set (it did, on 24 Dec: a kernel named "-smoke" ran all 200).
SMOKE = False
if SMOKE:
    N_PHOTOS = 6

# The 24 Dec result, picture by picture (ml/results/photo_refusal.json at commit 5d9cd2c). Carried in the job itself
# because the Kaggle bundle ships code, not results - and because a regression check should be readable beside the
# thing it checks.
BEFORE = json.loads("""{"000000003255.jpg":"not_ecg","000000011511.jpg":"not_ecg","000000015517.jpg":"layout_unknown","000000017207.jpg":"not_ecg","000000018519.jpg":"not_ecg","000000022371.jpg":"unreadable","000000031248.jpg":"not_ecg","000000032941.jpg":"not_ecg","000000035279.jpg":"not_ecg","000000041633.jpg":"not_ecg","000000043816.jpg":"not_ecg","000000046872.jpg":"not_ecg","000000048564.jpg":"not_ecg","000000050006.jpg":"not_ecg","000000050679.jpg":"not_ecg","000000050811.jpg":"not_ecg","000000050828.jpg":"not_ecg","000000051309.jpg":"not_ecg","000000053626.jpg":"not_ecg","000000060347.jpg":"not_ecg","000000064495.jpg":"layout_unknown","000000067180.jpg":"not_ecg","000000070774.jpg":"not_ecg","000000072795.jpg":"layout_unknown","000000073946.jpg":"not_ecg","000000080273.jpg":"not_ecg","000000080413.jpg":"layout_unknown","000000087875.jpg":"not_ecg","000000088485.jpg":"not_ecg","000000091615.jpg":"not_ecg","000000093353.jpg":"not_ecg","000000093965.jpg":"layout_unknown","000000097337.jpg":"not_ecg","000000097585.jpg":"not_ecg","000000104198.jpg":"not_ecg","000000109313.jpg":"not_ecg","000000111179.jpg":"not_ecg","000000115245.jpg":"not_ecg","000000116589.jpg":"not_ecg","000000126110.jpg":"unreadable","000000129812.jpg":"not_ecg","000000130613.jpg":"not_ecg","000000136033.jpg":"not_ecg","000000138241.jpg":"not_ecg","000000140286.jpg":"layout_unknown","000000142324.jpg":"not_ecg","000000157213.jpg":"not_ecg","000000159684.jpg":"not_ecg","000000160728.jpg":"not_ecg","000000163057.jpg":"not_ecg","000000164883.jpg":"not_ecg","000000168619.jpg":"layout_unknown","000000173091.jpg":"not_ecg","000000173383.jpg":"not_ecg","000000176799.jpg":"not_ecg","000000182417.jpg":"not_ecg","000000183437.jpg":"not_ecg","000000184978.jpg":"not_ecg","000000189775.jpg":"not_ecg","000000193162.jpg":"not_ecg","000000194832.jpg":"not_ecg","000000195754.jpg":"not_ecg","000000195842.jpg":"not_ecg","000000202228.jpg":"not_ecg","000000204871.jpg":"not_ecg","000000205333.jpg":"unreadable","000000206838.jpg":"not_ecg","000000207538.jpg":"not_ecg","000000217957.jpg":"not_ecg","000000218424.jpg":"not_ecg","000000223955.jpg":"layout_unknown","000000229659.jpg":"layout_unknown","000000231339.jpg":"layout_unknown","000000231527.jpg":"not_ecg","000000232538.jpg":"not_ecg","000000237316.jpg":"not_ecg","000000238013.jpg":"not_ecg","000000242411.jpg":"layout_unknown","000000244496.jpg":"unreadable","000000245173.jpg":"not_ecg","000000245764.jpg":"not_ecg","000000247917.jpg":"not_ecg","000000248334.jpg":"not_ecg","000000248631.jpg":"not_ecg","000000248980.jpg":"not_ecg","000000249786.jpg":"not_ecg","000000250758.jpg":"not_ecg","000000256916.jpg":"not_ecg","000000261036.jpg":"not_ecg","000000261796.jpg":"layout_unknown","000000263796.jpg":"not_ecg","000000266082.jpg":"not_ecg","000000267940.jpg":"not_ecg","000000268729.jpg":"not_ecg","000000279927.jpg":"not_ecg","000000280891.jpg":"not_ecg","000000286907.jpg":"layout_unknown","000000286994.jpg":"not_ecg","000000287667.jpg":"not_ecg","000000288430.jpg":"layout_unknown","000000289393.jpg":"not_ecg","000000289938.jpg":"not_ecg","000000292330.jpg":"layout_unknown","000000304180.jpg":"not_ecg","000000306893.jpg":"not_ecg","000000309495.jpg":"not_ecg","000000314294.jpg":"layout_unknown","000000314541.jpg":"not_ecg","000000319369.jpg":"not_ecg","000000319721.jpg":"not_ecg","000000320232.jpg":"not_ecg","000000322829.jpg":"not_ecg","000000322895.jpg":"not_ecg","000000323496.jpg":"not_ecg","000000327780.jpg":"not_ecg","000000344909.jpg":"layout_unknown","000000350679.jpg":"not_ecg","000000354547.jpg":"not_ecg","000000356427.jpg":"not_ecg","000000359781.jpg":"not_ecg","000000360960.jpg":"not_ecg","000000361586.jpg":"not_ecg","000000363840.jpg":"not_ecg","000000364126.jpg":"not_ecg","000000371677.jpg":"not_ecg","000000376625.jpg":"not_ecg","000000377239.jpg":"not_ecg","000000377946.jpg":"not_ecg","000000378454.jpg":"not_ecg","000000378605.jpg":"not_ecg","000000379533.jpg":"not_ecg","000000383384.jpg":"not_ecg","000000385190.jpg":"not_ecg","000000386134.jpg":"not_ecg","000000386912.jpg":"not_ecg","000000393014.jpg":"not_ecg","000000395388.jpg":"not_ecg","000000396338.jpg":"not_ecg","000000400161.jpg":"layout_unknown","000000401250.jpg":"not_ecg","000000402096.jpg":"layout_unknown","000000402433.jpg":"not_ecg","000000410428.jpg":"not_ecg","000000413404.jpg":"not_ecg","000000416256.jpg":"not_ecg","000000417876.jpg":"not_ecg","000000419201.jpg":"not_ecg","000000425221.jpg":"layout_unknown","000000425906.jpg":"not_ecg","000000427160.jpg":"not_ecg","000000430973.jpg":"layout_unknown","000000435880.jpg":"not_ecg","000000438269.jpg":"layout_unknown","000000438774.jpg":"not_ecg","000000438955.jpg":"layout_unknown","000000439854.jpg":"not_ecg","000000445792.jpg":"not_ecg","000000446117.jpg":"layout_unknown","000000446207.jpg":"not_ecg","000000449190.jpg":"not_ecg","000000450439.jpg":"unreadable","000000451571.jpg":"not_ecg","000000453841.jpg":"layout_unknown","000000455352.jpg":"layout_unknown","000000456496.jpg":"not_ecg","000000458054.jpg":"not_ecg","000000460160.jpg":"not_ecg","000000463527.jpg":"layout_unknown","000000466602.jpg":"not_ecg","000000467315.jpg":"not_ecg","000000469828.jpg":"not_ecg","000000470773.jpg":"not_ecg","000000471991.jpg":"not_ecg","000000475572.jpg":"layout_unknown","000000476415.jpg":"not_ecg","000000479155.jpg":"not_ecg","000000486046.jpg":"not_ecg","000000488251.jpg":"not_ecg","000000489924.jpg":"not_ecg","000000496571.jpg":"not_ecg","000000500716.jpg":"not_ecg","000000509131.jpg":"not_ecg","000000510329.jpg":"not_ecg","000000518326.jpg":"not_ecg","000000520301.jpg":"layout_unknown","000000527528.jpg":"layout_unknown","000000532481.jpg":"not_ecg","000000544306.jpg":"layout_unknown","000000546717.jpg":"not_ecg","000000547519.jpg":"not_ecg","000000547816.jpg":"layout_unknown","000000558854.jpg":"not_ecg","000000560371.jpg":"not_ecg","000000565469.jpg":"not_ecg","000000570782.jpg":"not_ecg","000000571598.jpg":"layout_unknown","000000572517.jpg":"not_ecg","000000574823.jpg":"layout_unknown","000000575500.jpg":"not_ecg","000000579307.jpg":"not_ecg"}""")
assert len(BEFORE) == 200, len(BEFORE)


def claims_an_ecg(message: str) -> bool:
    """Does the WORDING tell the person their picture holds an ECG?

    CORRECTED 25 Dec 2026. The first version asked whether the message contained "ecg traces" - and the honest
    `not_ecg` message says "we found **no** ECG traces or lead labels", so a test that denied an ECG was scored as
    claiming one. It marked 184 of 200 photographs as wrongly told, when the truth was the opposite. The bar did
    not move; a broken instrument was repaired, and this run says so in `scorer_corrected`.

    The phrases below are the two that actually claim an ECG, and the claim is now read from the API field the
    browser itself branches on (`ecg_found`), with this text test kept only to catch the two disagreeing."""
    m = message.lower()
    return "we found ecg traces" in m or "the traces from this photo" in m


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


def draw(seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return [names[i] for i in sorted(rng.choice(len(names), N_PHOTOS, replace=False).tolist())]


picked = {k: draw(s) for k, s in SEEDS.items()}
if not SMOKE:
    assert [os.path.basename(p) for p in picked["earlier"]] == sorted(BEFORE), \
        "seed 42 no longer draws the same 200 pictures: the dataset or numpy changed, and the check is void"
overlap = len({os.path.basename(p) for p in picked["fresh"]} & set(BEFORE))
print("seed 42 draws the same 200 pictures as 24 Dec; seed 7 shares", overlap, "of them")

# %% The digitiser, in its own environment, exactly as the site runs it
spec = tools.AHUS
tool = tools.setup(spec)
digitiser = photo.SubprocessDigitiser(tool.python, str(tool.root), timeout_s=PER_PICTURE_S)
print("digitiser ready at", tool.root, round((time.time() - T0) / 60, 1), "min")


class _Timeout(Exception):
    pass


def _ring(signum, frame):
    raise _Timeout()


signal.signal(signal.SIGALRM, _ring)


def one(path: str) -> dict:
    """One picture through the site's own flow, exactly as api/main.py read_image runs it."""
    t0 = time.time()
    row = {"name": os.path.basename(path)}
    signal.setitimer(signal.ITIMER_REAL, PER_PICTURE_S)
    try:
        page = photo.load_page(open(path, "rb").read())
        out = photo.digitise(digitiser, page, None)
        row["n_detected"] = int(out.get("n_detected") or 0)
        photo.read_page(page, out, None)                  # not_ecg, layout_unknown, unreadable
        row |= {"refused": False, "code": None, "message": None, "claims_ecg": False}
    except photo.PhotoError as e:
        # the claim is the API field the website branches on, not a guess from prose; the text test is a check
        said = e.extra.get("ecg_found") is True
        row |= {"refused": True, "code": e.code, "message": str(e), "claims_ecg": said,
                "ecg_found": e.extra.get("ecg_found"), "message_claims": claims_an_ecg(str(e)),
                "scorer_disagrees": said != claims_an_ecg(str(e))}
    except _Timeout:
        row |= {"refused": True, "code": "timed_out", "message": None, "claims_ecg": False}
    except Exception as e:  # the digitiser failing on a photo of a cat is still a refusal to the person
        row |= {"refused": True, "code": "digitiser_failed", "message": None, "claims_ecg": False,
                "detail": f"{type(e).__name__}: {e}"[:160]}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def measure(which: str) -> dict:
    paths = picked[which][:N_PHOTOS]
    rows = []
    for i, path in enumerate(paths):
        rows.append(one(path))
        if i % 10 == 0 or not rows[-1]["refused"] or rows[-1]["claims_ecg"]:
            print(which, i, rows[-1], round((time.time() - T0) / 60, 1), "min", flush=True)
    refused = [r for r in rows if r["refused"]]
    told = [r for r in refused if r["claims_ecg"]]
    return {
        "seed": SEEDS[which],
        "n": len(rows),
        "refused": len(refused),
        "share_refused": round(len(refused) / len(rows), 4),
        "bar": REFUSAL_BAR,
        "passes": bool(len(refused) / len(rows) >= REFUSAL_BAR),
        "by_code": dict(Counter(r["code"] for r in refused).most_common()),
        "accepted": [{"name": r["name"], "seconds": r["seconds"]} for r in rows if not r["refused"]],
        "wording": {
            "what": "Refused photographs told, in effect, that their picture holds an ECG.",
            "told_it_holds_an_ecg": len(told),
            "share": round(len(told) / len(rows), 4),
            "bar": WORDING_BAR,
            "passes": bool(len(told) / len(rows) <= WORDING_BAR),
            "named": [{"name": r["name"], "code": r["code"], "n_detected": r.get("n_detected"),
                       "message": r["message"]} for r in told],
            "rows_where_wording_and_field_disagree": [
                {"name": r["name"], "code": r["code"], "ecg_found": r.get("ecg_found"),
                 "message": r["message"]} for r in refused if r.get("scorer_disagrees")],
            "lead_labels_read": sorted({r.get("n_detected") for r in told}),
        },
        "seconds": {"median": float(np.median([r["seconds"] for r in rows])),
                    "max": float(np.max([r["seconds"] for r in rows]))},
        "rows": rows,
    }


# %% Draw A: the same 200 as 24 Dec, to prove no refusal moved
earlier = measure("earlier")
now = {r["name"]: r["code"] for r in earlier["rows"]}
moved = sorted(n for n, c in BEFORE.items() if now.get(n) != c)
earlier["same_code_as_before"] = not moved
# a count as well as the flag: a research register points at one figure, and a boolean cannot say "0 of 200" to
# someone reading the page. The flag alone also invites a label that means its opposite, which it got on 25 Dec.
earlier["codes_that_moved"] = len(moved)
earlier["moved"] = [{"name": n, "was": BEFORE[n], "now": now.get(n)} for n in moved]
earlier["compared_with"] = {"code_commit": "5d9cd2c", "when": "2026-12-24", "refused": 200,
                            "by_code": {"not_ecg": 161, "layout_unknown": 34, "unreadable": 5},
                            "told_it_holds_an_ecg": 39}
print("seed 42 again:", earlier["refused"], "refused,", len(moved), "codes moved,",
      earlier["wording"]["told_it_holds_an_ecg"], "told their picture holds an ECG (was 39)", flush=True)

# %% Draw B: 200 the wording has never been measured on
fresh = measure("fresh")

# %% The answer
from cardiosense_ml import results  # noqa: E402

payload = results.stamp({
    "name": "photo_refusal",
    "scorer_corrected": "25 Dec 2026: the first run of this job scored a refusal as claiming an ECG whenever its "
                        "text held the words 'ecg traces' - which the honest 'we found no ECG traces' message does. "
                        "It reported 184 of 200 wrongly told, the opposite of the truth. The claim is now taken "
                        "from the `ecg_found` field the browser branches on, and `scorer_disagrees` counts any row "
                        "where the wording and the field do not agree. The 1% bar was not changed.",
    "what": "How often the photo reader refuses an ordinary photograph that is not an ECG, and how often a refused "
            "photograph is wrongly told its picture holds an ECG. Bars fixed before measuring: at least 99% refused "
            "(plan A6.1), at most 1% told their picture holds an ECG.",
    "source": "COCO 2017 val images (Kaggle xthink/coco-2017-val-images), 200 drawn with seed 7",
    "digitiser": {"name": tool.name, "info": tool.info},
    "cut_offs": {"MIN_ROWS": photo.MIN_ROWS, "MIN_ROW_WIDTH": photo.MIN_ROW_WIDTH,
                 "MAX_LAYOUT_COST": photo.MAX_LAYOUT_COST, "MIN_LEADS_READ": photo.MIN_LEADS_READ,
                 "LABELS_SEEN": photo.LABELS_SEEN},
    **{k: v for k, v in fresh.items() if k != "rows"},
    "passes": bool(fresh["passes"] and fresh["wording"]["passes"] and earlier["same_code_as_before"]),
    "refusals_pass": fresh["passes"],
    "wording_pass": fresh["wording"]["passes"],
    "earlier_draw": earlier,
    "not_claimed": "Everyday photographs are not an adversary: this says nothing about a picture chosen to look like "
                   "an ECG (lined paper, a barcode, a seismograph).",
    "rows": fresh["rows"],
})
json.dump(payload, open("/kaggle/working/photo_refusal.json", "w"), indent=1)
print(json.dumps({k: payload[k] for k in ("n", "refused", "share_refused", "bar", "refusals_pass", "wording_pass",
                                          "passes", "by_code")}, indent=1))
print("wording:", json.dumps(payload["wording"], indent=1)[:1200])
print("accepted:", [r["name"] for r in payload["accepted"]])
print("seed 42 regression: same codes as 24 Dec =", earlier["same_code_as_before"], earlier["moved"][:5])
print("total", round((time.time() - T0) / 60), "min")
