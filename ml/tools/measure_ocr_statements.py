"""Can the OCR we serve read the printed text of a real hospital printout? Run here, not on Kaggle.

    python ml/tools/measure_ocr_statements.py --images <dir with D2/D2_xxxxxx/D2_xxxxxx_lNN.jpg> \
        --out ml/results/ocr_statements.json

WHY THIS RUNS LOCALLY
  It was written as a Kaggle job and could not run there: `rapidocr_onnxruntime` requires Python below 3.13 and
  Kaggle's kernels are on 3.13, so pip refused every version (24 Dec 2026). Pinning a different engine to make the
  job run would measure something the site does not serve. This machine has the pinned 1.4.4 on Python 3.11, the
  same engine and version as the Space (api/requirements-photo.txt), so the measurement here is of the real thing.
  (The same trap is waiting in ml/kaggle/job_photo_e2e.py, which pip-installs the same package.)

PRE-REGISTRATION (fixed before this ran; not to be moved afterwards)
  The bar is the plan's, section A11 ("Paper ECG translator", "Finished when"), written 14 Dec 2026: **"OCR reads at
  least 95% of statement lines correctly on every real printout set with printed text (South Asian hospital images,
  ECG-Image-Database thermal paper and scans), against an answer key we type from the images."**

  The set: ECG-Image-Database D2 (Akershus) - real Schiller AT-102 G2 printouts, scanned once and photographed by
  two phones. The South Asian set (Mendeley gwbz3fsgp8) is not measured here; the plan's bar is per set and that
  one's licence has not been confirmed from its own page yet.

  The key: `cardiosense_ml/vision/d2_text_key.json`, 71 statement lines across 12 records, typed by eye from the
  scanner images on 24 Dec 2026 **before this measurement was written**, under a rule fixed in that file.

  PASS: at least 95% of the key's lines read correctly **on each of the three captures separately**. A set is not
  passed by averaging a scanner over two phones. Correct means exact after case and whitespace-run normalisation;
  see cardiosense_ml/vision/ocr_check.py.

  If it fails, the engine is NOT swapped or tuned to this set to make it pass. The number goes on the record, and
  any change is measured on a set this one has not seen.

DISCLOSED: a one-page smoke test was run before any of this was written
  One scanner page was put through the served path on this machine to check the idea worked. It showed the engine
  reading the Norwegian nearly right but running words together ("Normalelektriskakse") and transliterating the
  Nordic letters. **The bar was not changed** - running words together is a reading error, and the statement
  dictionary matches on words, so it is a real failure for a person. Three nested figures were added afterwards,
  each with no bar, to show which fault costs what. Adding a diagnostic after a peek is honest; moving a bar would
  not be.

PRE-REGISTRATION FOR THE FILTERING (fixed 25 Dec 2026, before set D was measured)
  The plan sets a bar for reading a line, none for deciding which read lines to show a person as the machine's
  statements. On 24 Dec that decision was measured for the first time and 84% of what it offered was not a
  statement at all - the printer's catalogue number, the page number - so a bar is set here:

    PASS: at least 90% of what is offered on each capture is a statement, AND the filter loses no more than 5
    points of what was read (shown-recall >= read-recall - 0.05), so precision is not bought by throwing the
    machine's words away.

  "Is a statement" is judged tolerantly, and deliberately: an offered line counts if some key line is within a
  character error rate of 0.3 (cardiosense_ml/vision/ocr_check.JUNK_CER). A statement the engine joined up or
  transliterated is the machine's words imperfectly read, not junk; the printer's part number is junk however it
  is spelt. That rule was fixed before the filtering was measured on any unseen page.

  Measured once on set D (records 37-48). Sets A, B and C are spent and may be tuned on; D may not.

  Corrected 28 Dec 2026: this said D's key was typed "before the filter existed". It was not. In order, on 25 Dec
  (IST): first version of the filter 17:04, D's key typed 17:12, this bar written 17:13, the filter changed at 17:17
  and 17:23 and the counting rule at 17:27, D read for the first time at 17:41. Every change was made on set A and no
  OCR had been run on D, but whoever finished the filter had already read D's wording to type the key, so D was
  unseen by the code and not by its author. A blind key needs someone else to type it.

ALSO MEASURED, NO BAR
  - What the person is actually shown: `ocr.statement_lines` decides which read lines are offered as machine
    statements, and it can fail both ways - dropping a real statement, or offering the printer's part number as one.
  - The same pages at full resolution, to separate "the engine cannot read this print" from "our own downscaling to
    2400 px throws it away". The bar is judged on the served path.
  - The printed measurements, where the database did not black them out, through `ocr.parse_header`.

NOT CLAIMED
  Reading a line is not understanding it. The statement dictionary covers machines sold in India and is written in
  English, so these Norwegian lines will not match it. That is a separate question and this does not answer it.

The images are CC BY-ND 4.0 and are never copied into this repository; point --images at a directory outside it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from cardiosense_ml import results  # noqa: E402
from cardiosense_ml.vision import ocr, ocr_check  # noqa: E402

BAR = 0.95
KEYS = "ml/cardiosense_ml/vision"
VARIANTS = {"00": "flatbed scanner", "01": "iPhone 16 Pro Max photo", "02": "OnePlus Nord CE 2 photo"}
NUMBERS = {"heart_rate_bpm": "heart_rate_bpm", "pr_ms": "pr_ms", "qrs_ms": "qrs_ms", "qt_ms": "qt_ms"}


def find(images: Path, record: str, variant: str) -> Path | None:
    for ext in ("jpg", "jpeg", "png"):
        p = images / "D2" / record / f"{record}_l{variant}.{ext}"
        if p.exists():
            return p
    return None


def about_the_key(name: str, key: dict) -> dict:
    """Which key was used and what it says about itself, read from the key, so the record cannot name another one."""
    why = [v for k, v in key.items() if k.startswith("_why_a_")]
    return {"file": f"{KEYS}/{name}", "typed_on": key["_typed_on"], "typed_by": key["_typed_by"],
            "rule": key["_statement_rule"],
            "typed_before": {k: v for k, v in key.items() if k.startswith("_typed_before")},
            "why_this_key": why[0] if why else None}


def amend(path: Path, on: str, judge: bool) -> None:
    """Correct what a finished run says ABOUT itself, from its own contents. No page is read again and no measured
    figure changes; what was altered, and when, is written into the file."""
    d = json.loads(path.read_text(encoding="utf-8"))
    did = []
    key = json.loads((ROOT / KEYS / d["answer_key_file"]).read_text(encoding="utf-8"))
    about = about_the_key(d["answer_key_file"], key)
    if d["answer_key"] != about:
        did.append(f"answer_key named {d['answer_key']['file']}; the key used was {about['file']} (answer_key_file)")
        d["answer_key"] = about
    if judge:
        verdict = ocr_check.judge_filter(d["served"]["by_capture"], d["survived_to_the_person_no_bar"]["by_capture"])
        if d.get("filtering") != verdict:
            did.append("filtering added: the pre-registered filtering bar, judged on this file's own counts")
            d["filtering"] = verdict
    if did:
        d.setdefault("amended", []).append({"on": on, "what": did, "pages_read_again": 0})
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.name}: {did or 'nothing to correct'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--amend", nargs="+", type=Path, metavar="RESULT",
                    help="correct what finished runs say about themselves; reads no page (see amend())")
    ap.add_argument("--amend-date", help="the day of the correction, YYYY-MM-DD")
    ap.add_argument("--judge-filter", action="store_true",
                    help="with --amend: also judge the filtering bar. Only for runs made after that bar was written")
    ap.add_argument("--key", default="d2_text_key.json",
                    help="d2_text_key.json (records 1-12, spent) or d2_text_key_holdout.json (13-24, used once)")
    ap.add_argument("--columns", choices=("on", "off"), default="on",
                    help="off finds no column starts, so only the wide-gap rule splits a line, as before 25 Dec 2026. "
                         "It does NOT undo the other half of that fix, the order lines are kept in: for the exact old "
                         "code, run the old commit (68e07cf)")
    a = ap.parse_args()
    if a.amend:
        if not a.amend_date:
            ap.error("--amend needs --amend-date")
        for path in a.amend:
            amend(path, a.amend_date, a.judge_filter)
        return 0
    if not (a.images and a.out):
        ap.error("--images and --out are needed to measure")

    if a.columns == "off":
        ocr.COLUMN_SUPPORT = 10 ** 9
    key = json.loads((Path(ocr.__file__).with_name(a.key)).read_text(encoding="utf-8"))
    records = key["records"]
    if ocr.engine() is None:
        print("the OCR engine did not load: nothing can be measured", file=sys.stderr)
        return 2
    from PIL import Image

    t0 = time.time()
    rows = []
    for record, want in records.items():
        for variant in VARIANTS:
            path = find(a.images, record, variant)
            row = {"record": record, "variant": variant}
            if path is None:
                row["error"] = "no image file"
                rows.append(row)
                print(f"{record} {variant}: MISSING", flush=True)
                continue
            rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            t = time.time()
            # the body of ocr.read_printout for an image, written out so a reader can see it is the served path
            lines = ocr.read_lines(rgb)
            texts = [ln["text"] for ln in lines]
            row["served"] = ocr_check.score_page(texts, want["statements"])
            row["shown"] = ocr_check.score_page(ocr.statement_lines(lines), want["statements"], count_offered=True)
            row["printed_header"] = ocr.parse_header(texts)
            row["seconds"] = round(time.time() - t, 1)
            old = ocr.MAX_SIDE
            try:
                ocr.MAX_SIDE = int(max(rgb.shape[:2]))
                row["full_resolution"] = ocr_check.score_page([x["text"] for x in ocr.read_lines(rgb)],
                                                              want["statements"])
            finally:
                ocr.MAX_SIDE = old
            rows.append(row)
            print(f"{record} {variant}: read {row['served']['share']}  shown {row['shown']['share']}  "
                  f"full {row['full_resolution']['share']}  {row['seconds']}s", flush=True)

    def pooled(which: str) -> dict:
        by = {v: ocr_check.pooled([r[which] for r in rows if r["variant"] == v and which in r], BAR)
              for v in VARIANTS}
        for v, name in VARIANTS.items():
            by[v]["what"] = name
        lines = sum(b["lines"] for b in by.values())
        read = sum(b["read"] for b in by.values())
        return {"by_capture": by, "lines": lines, "read": read,
                "share": round(read / lines, 4) if lines else None,
                "every_capture_passes": all(b["passes"] for b in by.values())}

    def printed_numbers() -> dict:
        out = {}
        for field, mine in NUMBERS.items():
            got = right = 0
            for r in rows:
                truth = records.get(r["record"], {}).get("measurements", {}).get(field)
                if truth is None or "printed_header" not in r:
                    continue
                got += 1
                right += int(r["printed_header"].get(mine) == truth)
            out[field] = {"printed_and_known": got, "read_exactly": right,
                          "share": round(right / got, 4) if got else None}
        return out

    served, shown, full = pooled("served"), pooled("shown"), pooled("full_resolution")
    worst = sorted(({"record": r["record"], "variant": r["variant"], **x}
                    for r in rows if "served" in r for x in r["served"]["rows"] if not x["read"]),
                   key=lambda x: -x["cer"])
    payload = results.stamp({
        "name": "ocr_statements",
        "what": "Can the OCR the site serves read the printed statement lines of a real hospital printout? Measured "
                "against an answer key typed from the images by eye before the measurement was written. Bar from "
                "the plan (A11), fixed 14 Dec 2026: at least 95% of statement lines on every real set.",
        "source": "ECG-Image-Database D2 (Akershus): 12 records, limb page, scanned once and photographed twice",
        "answer_key_file": a.key,
        "column_breaks": a.columns,
        "ran_where": "the build machine, not Kaggle: rapidocr_onnxruntime needs Python < 3.13 and Kaggle is on 3.13",
        "answer_key": about_the_key(a.key, key),
        "engine": {"name": "rapidocr_onnxruntime", "version": "1.4.4",
                   "models": "PP-OCRv4 detection + recognition, ONNX Runtime, CPU",
                   "max_side_served": ocr.MAX_SIDE, "min_score": ocr.MIN_SCORE},
        "bar": BAR,
        "passes": served["every_capture_passes"],
        "served": served,
        "survived_to_the_person_no_bar": shown,
        "filtering": ocr_check.judge_filter(served["by_capture"], shown["by_capture"]),
        "full_resolution_no_bar": full,
        "printed_numbers_no_bar": printed_numbers(),
        "worst_lines": worst[:25],
        "not_claimed": "Reading a line is not understanding it: the statement dictionary covers machines sold in "
                       "India and is written in English, so these Norwegian lines test the reading only.",
        "seconds": {"median_per_page": float(np.median([r["seconds"] for r in rows if "seconds" in r])),
                    "total_min": round((time.time() - t0) / 60, 1)},
        "rows": rows,
    })
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passes": payload["passes"],
                      "served": {k: served[k] for k in ("lines", "read", "share")},
                      "by_capture": {v: served["by_capture"][v]["share"] for v in VARIANTS},
                      "ignoring_spaces": {v: served["by_capture"][v]["share_ignoring_spaces"] for v in VARIANTS},
                      "shown_junk": shown.get("by_capture", {}).get("00", {}).get(
                          "share_of_what_is_shown_that_is_not_a_statement"),
                      "full_resolution": {k: full[k] for k in ("lines", "read", "share")}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
