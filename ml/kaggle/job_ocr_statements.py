"""Kaggle CPU job (internet on): can the OCR we ship read the printed text of a real hospital printout?

PRE-REGISTRATION (fixed before this ran; not to be moved afterwards)
===================================================================
The bar is the plan's, section A11 ("Paper ECG translator", "Finished when"), written 14 Dec 2026:
**"OCR reads at least 95% of statement lines correctly on every real printout set with printed text (South Asian
hospital images, ECG-Image-Database thermal paper and scans), against an answer key we type from the images."**

This measures one of those sets: **ECG-Image-Database D2**, Akershus University Hospital - real Schiller AT-102 G2
printouts on thermal paper, scanned and photographed. The South Asian set (the open Pakistani images on Mendeley) is
not measured here; its licence has not been checked yet, and the plan's bar is per set.

The answer key
  `cardiosense_ml/vision/d2_text_key.json`: 71 statement lines across 12 records, typed by eye from the scanner
  images on 24 Dec 2026 **before this job was written or run**, under a rule fixed in that file - a statement line is
  any printed line of the right-hand diagnosis column, verbatim, including the verdict and the report status, and a
  machine-wrapped statement counts as the two lines it is printed as. The same paper was scanned once and
  photographed by two phones, so one key scores three captures of identical text: 213 line-readings in all.

Correct, exactly
  A line is read correctly if some OCR line matches it after lowercasing and collapsing runs of whitespace - and
  nothing else. No fuzzy credit, no punctuation forgiveness. Reported beside it, with NO bar attached: the character
  error rate of the closest OCR line, how many key lines were missed entirely rather than misread, and every failed
  line verbatim so a person can look at it.

Decided in advance
  - PASS: at least 95% of the 71 key lines read correctly, **on each of the three captures separately**. A set is not
    passed by averaging a scanner over two phones.
  - The OCR engine is NOT swapped, retrained or tuned to this set to make it pass. If it fails, the number goes on
    the record and any change is measured on a set this one has not seen.
  - These pages are Norwegian. If the failures are concentrated on the letters æ, ø and å, that is worth knowing and
    will be reported - but it is an explanation, not an excuse, and it does not move the bar.
  - Second, no-bar figure: the same pages at full resolution, to separate "the engine cannot read this print" from
    "our own downscaling to 2400 px throws it away". The product's own path is the one the bar is judged on.

Also measured, no bar
  - What the person is actually shown. Reading a line is not the end of it: `ocr.statement_lines` decides which read
    lines are offered as machine statements, and it can fail both ways - dropping a real statement, or offering the
    printer's footer as one. Both directions are counted, because a visitor sees the result of both.
  - The printed measurements (rate, PR, QRS, QT) where the database did not black them out, against the same typed
    key, through `ocr.parse_header`. The plan sets no bar for these; the number is worth having anyway, because the
    site shows the printed value beside its own and flags a disagreement.

Not claimed
  Nothing here is about whether a statement is *understood* - the dictionary that turns a machine statement into
  plain words covers machines sold in India and is written in English, so Norwegian lines will not match it. That is
  a separate question from reading them, and this job does not pretend to answer it.

DISCLOSED: a one-page smoke test was run before launching
  After this file was written, one page was put through the served path on the build machine to check the job works
  at all. It showed the engine reading the Norwegian nearly right but running words together ("Normalelektriskakse")
  and transliterating the Nordic letters (it read "Fodselsdato" where the paper prints "Fødselsdato"). **The bar was not
  changed**, and it will not be: running words together is a reading error. But three nested figures were added
  afterwards, each with NO bar, so a reader can see which fault costs what:
    read_exactly      the bar: case and whitespace runs forgiven, nothing else
    ignoring_spaces   the same, with every space removed from both sides - did it get the characters right?
    ignoring_letters  the same again, with ae/o/a folded - were the Nordic letters the whole problem?
  Adding a diagnostic after a smoke test is honest; moving the bar after one would not be.

Output /kaggle/working/ocr_statements.json.
"""
# %% Setup
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter

T0 = time.time()
BAR = 0.95
VARIANTS = {"00": "flatbed scanner", "01": "iPhone 16 Pro Max photo", "02": "OnePlus Nord CE 2 photo"}
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py",
                                                             recursive=True)[0])))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidocr_onnxruntime==1.4.4"], check=True)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cardiosense_ml.vision import bench, ocr  # noqa: E402

KEY = json.loads((__import__("pathlib").Path(ocr.__file__).with_name("d2_text_key.json")).read_text("utf-8"))
RECORDS = KEY["records"]
print("key:", len(RECORDS), "records,", sum(len(v["statements"]) for v in RECORDS.values()), "statement lines")
assert ocr.engine() is not None, "the OCR engine did not load: nothing can be measured"


def norm(s: str) -> str:
    """The only forgiveness the bar allows: case and runs of whitespace."""
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def cer(a: str, b: str) -> float:
    """Character error rate of b against a (Levenshtein / len(a)), 0 = identical."""
    a, b = norm(a), norm(b)
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


NORDIC = set("æøåÆØÅ")
FOLD = str.maketrans({"æ": "ae", "ø": "o", "å": "a", "Æ": "ae", "Ø": "o", "Å": "a"})


def nospace(s: str) -> str:
    return re.sub(r"\s+", "", norm(s))


def folded(s: str) -> str:
    return nospace(s).translate(FOLD)


def score_page(lines: list[str], want: list[str], count_junk: bool = False) -> dict:
    got = [norm(x) for x in lines]
    rows = []
    no_sp = {nospace(x) for x in lines}
    fold = {folded(x) for x in lines}
    for line in want:
        n = norm(line)
        exact = n in got
        best = min(got, key=lambda g: cer(n, g)) if got else ""
        rows.append({"want": line, "read": exact, "closest": best if not exact else None,
                     "cer": round(cer(n, best), 3) if not exact else 0.0,
                     "ignoring_spaces": nospace(line) in no_sp,      # no bar: were the characters right?
                     "ignoring_letters": folded(line) in fold,       # no bar: were ae/o/a the whole problem?
                     "missed_entirely": (not exact) and cer(n, best) > 0.6,
                     "has_nordic": bool(NORDIC & set(line))})
    read = sum(r["read"] for r in rows)
    junk = None
    if count_junk:   # the other direction: what did the person get shown that is not on the page as a statement?
        keyed = {nospace(x) for x in want}
        junk = [x for x in lines if nospace(x) not in keyed]
    return {"lines": len(rows), "read": read, "share": round(read / len(rows), 4) if rows else None,
            "offered": len(lines) if count_junk else None,
            "offered_not_a_statement": None if junk is None else len(junk),
            "junk_shown": None if junk is None else junk,
            "read_ignoring_spaces": sum(r["ignoring_spaces"] for r in rows),
            "read_ignoring_letters": sum(r["ignoring_letters"] for r in rows),
            "missed_entirely": sum(r["missed_entirely"] for r in rows),
            "median_cer_of_failures": round(float(np.median([r["cer"] for r in rows if not r["read"]])), 3)
            if read < len(rows) else 0.0,
            "rows": rows}


# %% Every page, the product's own way and then at full resolution
base = bench.database_root()
pages = []
for rid in RECORDS:
    for v in VARIANTS:
        p = bench.image_path(base, "D2", rid, f"l{v}")
        pages.append({"record": rid, "variant": v, "path": p})
missing = [p for p in pages if not p["path"]]
print(len(pages), "pages,", len(missing), "missing", flush=True)

out_rows = []
for i, pg in enumerate(pages):
    row = {"record": pg["record"], "variant": pg["variant"]}
    if not pg["path"]:
        row["error"] = "no image file"
        out_rows.append(row)
        continue
    rgb = np.asarray(Image.open(pg["path"]).convert("RGB"), dtype=np.uint8)
    want = RECORDS[pg["record"]]["statements"]
    t0 = time.time()
    # exactly the body of ocr.read_printout for an image, written out so a reader can see it is the served path
    lines = ocr.read_lines(rgb)
    texts = [ln["text"] for ln in lines]
    row["served"] = score_page(texts, want)                      # the bar: did the OCR read the line at all
    row["shown"] = score_page(ocr.statement_lines(lines), want, count_junk=True)  # no bar: what the person gets
    row["printed_header"] = ocr.parse_header(texts)
    row["seconds_served"] = round(time.time() - t0, 1)
    old = ocr.MAX_SIDE                                           # no bar: the engine, or our own downscaling?
    try:
        ocr.MAX_SIDE = max(rgb.shape[:2])
        row["full_resolution"] = score_page([x["text"] for x in ocr.read_lines(rgb)], want)
    finally:
        ocr.MAX_SIDE = old
    out_rows.append(row)
    print(i, pg["record"], pg["variant"], "read", row["served"]["share"], "shown", row["shown"]["share"],
          "full", row["full_resolution"]["share"], round((time.time() - T0) / 60, 1), "min", flush=True)


# %% The answer
def summarise(which: str) -> dict:
    by_variant = {}
    for v, name in VARIANTS.items():
        mine = [r for r in out_rows if r.get("variant") == v and which in r]
        lines = sum(r[which]["lines"] for r in mine)
        read = sum(r[which]["read"] for r in mine)
        nordic_fail = sum(1 for r in mine for x in r[which]["rows"] if not x["read"] and x["has_nordic"])
        fails = sum(1 for r in mine for x in r[which]["rows"] if not x["read"])
        by_variant[v] = {
            "what": name, "pages": len(mine), "lines": lines, "read": read,
            "share": round(read / lines, 4) if lines else None,
            "passes": bool(lines and read / lines >= BAR),
            "share_ignoring_spaces": round(sum(r[which]["read_ignoring_spaces"] for r in mine) / lines, 4)
            if lines else None,
            "share_ignoring_letters": round(sum(r[which]["read_ignoring_letters"] for r in mine) / lines, 4)
            if lines else None,
            "missed_entirely": sum(r[which]["missed_entirely"] for r in mine),
            "failures_with_a_nordic_letter": nordic_fail, "failures": fails,
            "share_of_failures_with_a_nordic_letter": round(nordic_fail / fails, 4) if fails else None,
        }
    lines = sum(b["lines"] for b in by_variant.values())
    read = sum(b["read"] for b in by_variant.values())
    out = {"by_variant": by_variant, "lines": lines, "read": read,
           "share": round(read / lines, 4) if lines else None,
           "every_capture_passes": all(b["passes"] for b in by_variant.values())}
    offered = [r[which] for r in out_rows if which in r and r[which].get("offered") is not None]
    if offered:   # only the product-level pass counts what was offered to the person
        out["offered"] = sum(o["offered"] for o in offered)
        out["offered_not_a_statement"] = sum(o["offered_not_a_statement"] for o in offered)
        out["share_of_what_is_shown_that_is_not_a_statement"] = (
            round(out["offered_not_a_statement"] / out["offered"], 4) if out["offered"] else None)
    return out


served_sum, full_sum, shown_sum = summarise("served"), summarise("full_resolution"), summarise("shown")


def printed_numbers() -> dict:
    """The printed measurements the site shows beside its own, against the typed key. No bar in the plan."""
    pairs = {"heart_rate_bpm": "heart_rate_bpm", "pr_ms": "pr_ms", "qrs_ms": "qrs_ms", "qt_ms": "qt_ms"}
    out = {}
    for field, mine in pairs.items():
        got = right = 0
        for r in out_rows:
            truth = RECORDS.get(r.get("record"), {}).get("measurements", {}).get(field)
            if truth is None or "printed_header" not in r:
                continue
            got += 1
            right += int(r["printed_header"].get(mine) == truth)
        out[field] = {"printed_and_known": got, "read_exactly": right,
                      "share": round(right / got, 4) if got else None}
    return out
worst = sorted(({"record": r["record"], "variant": r["variant"], **x}
                for r in out_rows if "served" in r for x in r["served"]["rows"] if not x["read"]),
               key=lambda x: -x["cer"])

from cardiosense_ml import results  # noqa: E402

payload = results.stamp({
    "name": "ocr_statements",
    "what": "Can the OCR the site serves read the printed statement lines of a real hospital printout? Measured "
            "against an answer key typed from the images by eye before the job was run. Bar from the plan (A11), "
            "fixed 14 Dec 2026: at least 95% of statement lines on every real set with printed text.",
    "source": "ECG-Image-Database D2 (Akershus): 12 records, limb page, scanned once and photographed by two phones",
    "answer_key": {"file": "ml/cardiosense_ml/vision/d2_text_key.json", "typed_on": KEY["_typed_on"],
                   "typed_by": KEY["_typed_by"], "rule": KEY["_statement_rule"],
                   "typed_before_any_ocr_was_run": KEY["_typed_before_any_ocr_was_run"]},
    "engine": {"name": "rapidocr_onnxruntime", "version": "1.4.4", "models": "PP-OCRv4 detection + recognition, ONNX",
               "max_side_served": ocr.MAX_SIDE, "min_score": ocr.MIN_SCORE},
    "bar": BAR,
    "passes": served_sum["every_capture_passes"],
    "served": served_sum,
    "full_resolution_no_bar": full_sum,
    "survived_to_the_person_no_bar": shown_sum,
    "printed_numbers_no_bar": printed_numbers(),
    "worst_lines": worst[:25],
    "not_claimed": "Reading a line is not understanding it: the statement dictionary covers machines sold in India "
                   "and is written in English, so these Norwegian lines are a test of the reading only.",
    "seconds": {"median_per_page": float(np.median([r["seconds_served"] for r in out_rows if "seconds_served" in r]))},
    "rows": out_rows,
})
json.dump(payload, open("/kaggle/working/ocr_statements.json", "w"), indent=1)
print(json.dumps({"passes": payload["passes"], "served": {k: served_sum[k] for k in ("lines", "read", "share")},
                  "by_variant": {v: served_sum["by_variant"][v]["share"] for v in VARIANTS},
                  "full_resolution": {k: full_sum[k] for k in ("lines", "read", "share")}}, indent=1))
print("total", round((time.time() - T0) / 60), "min")
