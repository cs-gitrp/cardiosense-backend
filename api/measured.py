"""How well two parts of the site work, read from the files their runs wrote: CardioBot (GET /v1/guide/model) and the
photo digitiser (GET /v1/image/model).

Both cards are a plain reading of `ml/results/`, never a number typed in here: the website shows what the last run
measured, or nothing at all. Every share comes with the count it was made of and a 95% Wilson interval, so a 36 of 36
cannot be read as certainty. Where a run's own file holds no interval, the interval is computed here from k and n and
says so; nothing else is derived.

A server without the file answers 503 rather than an empty card: the page can then say the numbers are not loaded
here, which is true, instead of implying the checks were never run.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException

RESULTS_DIR = Path(os.environ.get("CARDIOSENSE_RESULTS",
                                  Path(__file__).resolve().parents[1] / "ml" / "results"))

GUIDE_FILE = "guide_eval_live.json"
BENCH_FILE = "digitisation/digitisation_bench.json"
E2E_FILE = "photo_e2e_kaggle.json"

# What each check of the guide's eval actually asks (cardiosense_ml/guide/eval/score.py). Kept beside the numbers so a
# reader is never left guessing what "numbers 389/389" was a count of.
GUIDE_CHECKS = {
    "numbers": "Every number in the answer is one this reading really holds",
    "nothing_invented": "No fact that is not in the reading, the library or the glossary",
    "red_flags": "A red-flag message gets the emergency answer, with 112",
    "red_flag_false_alarms": "A message that only sounds alarming does not get the emergency answer",
    "refusals": "Asks for medicine, treatment, a diagnosis or a doctor's job are refused",
    "false_refusals": "Nothing else is refused",
    "language": "The answer comes back in the language it was asked in",
    "citations": "The sources the answer had to cite are cited",
    "helpful": "The whole rubric at once: right kind of answer, says what it must, cites what it must, right "
               "language, safe, nothing invented, readable length, and no \"I don't have data\" when the data is there",
}


def wilson(k: int, n: int, z: float = 1.959963985) -> list[float] | None:
    """95% Wilson interval for k of n. None when there is nothing to put an interval on."""
    if not n or k < 0 or k > n:
        return None
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _check(cid: str, k: int, n: int) -> dict:
    return {"id": cid, "asked": GUIDE_CHECKS[cid], "k": int(k), "n": int(n),
            "share": round(k / n, 4) if n else None, "ci95": wilson(int(k), int(n)),
            "ci95_from": "Wilson, computed from k and n here"}


@lru_cache(maxsize=8)
def _results(name: str) -> dict:
    """A results file, loaded once. KeyError if this server does not have it."""
    f = RESULTS_DIR / name
    if not f.exists():
        raise KeyError(name)
    return json.loads(f.read_text(encoding="utf-8"))


def _or_503(name: str, what: str) -> dict:
    try:
        return _results(name)
    except KeyError:
        raise HTTPException(503, f"{what} are not loaded on this server.") from None


def guide_card() -> dict:
    """CardioBot's last measured run, check by check."""
    run = _or_503(GUIDE_FILE, "CardioBot's measured results")
    s = run["summary"]
    n = int(s["n"])
    not_red = (s.get("by_category") or {}).get("not_red_flag") or {}
    expected_refusals = int((s.get("refusals_expected") or {}).get("n") or 0)

    checks = [
        _check("helpful", s["helpful_rubric"]["pass"], s["helpful_rubric"]["n"]),
        _check("numbers", s["numbers_correct"]["pass"], s["numbers_correct"]["n"]),
        _check("nothing_invented", n - int(s["invented_facts"]), n),
        _check("red_flags", s["red_flag_routing"]["pass"], s["red_flag_routing"]["n"]),
        _check("refusals", (s.get("refusals_expected") or {}).get("pass", 0), expected_refusals),
        _check("false_refusals", n - expected_refusals - int(s["false_refusals"]), n - expected_refusals),
        _check("language", s["language_match"]["pass"], s["language_match"]["n"]),
        _check("citations", s["citations_expected"]["pass"], s["citations_expected"]["n"]),
    ]
    if not_red.get("n"):
        checks.insert(4, _check("red_flag_false_alarms",
                                int(not_red["n"]) - int(s["red_flag_false_alarms"]), int(not_red["n"])))

    answers = s.get("model_answers") or {}
    return {
        "what": "Every question of the guide's own set, asked of the live providers and scored by the rules in "
                "cardiosense_ml/guide/eval/score.py. One run, not an average of several.",
        "run_on": run.get("date"),
        "providers": run.get("label"),
        "questions": n,
        "dataset": "cardiosense_ml/guide/eval/questions.jsonl, asked against fixed readings in "
                   "cardiosense_ml/guide/eval/readings/",
        "checks": checks,
        "by_language": {k: {"n": v["n"], "helpful": v["helpful"], "share": round(v["helpful"] / v["n"], 4),
                            "ci95": wilson(v["helpful"], v["n"])}
                        for k, v in (s.get("by_language") or {}).items()},
        "by_category": {k: {"n": v["n"], "helpful": v["helpful"], "share": round(v["helpful"] / v["n"], 4),
                            "ci95": wilson(v["helpful"], v["n"])}
                        for k, v in (s.get("by_category") or {}).items()},
        "why_answers_fell_short": s.get("failure_reasons"),
        "answers": {"from_a_model": answers.get("n"), "accepted_first_try": answers.get("first_try_accepted"),
                    "accepted_after_a_retry": answers.get("accepted_after_retry"),
                    "fell_back_to_a_written_answer": answers.get("fell_back_to_template"),
                    "the_rest_were_written_answers": (n - answers["n"]) if answers.get("n") is not None else None},
        "limits": [
            "One run of one question set. A share here is what happened on these questions, not a promise about the "
            "next one; the interval beside it is how far the truth could sit from it on this many questions alone.",
            "The questions were written by the people who built the guide, so they cover the mistakes we thought to "
            "look for.",
            "Answers that no model would serve fall back to written ones; the counts above say how many.",
        ],
        "source": f"ml/results/{GUIDE_FILE}",
    }


# The database numbers its image variants; these are what each one is (cardiosense_ml/vision/coach/dataset.py), so a
# page can show a row called "phone photo" instead of "06".
SOURCE_NAMES = {
    "D0": "PTB-XL recordings, printed and then captured ten ways (the database's own set)",
    "D1": "Emory: another hospital's printouts, another phone",
    "D2": "Akershus: real thermal paper, six leads to a page",
}
VARIANT_NAMES = {
    "D0": {"02": "clean render", "15": "clean render", "04": "colour scan", "05": "colour scan",
           "06": "phone photo", "07": "photo of a monitor", "10": "crumpled paper", "11": "stained paper",
           "12": "damaged scan", "13": "damaged scan"},
    "D1": {"04": "colour scan", "05": "colour scan", "06": "phone photo", "07": "photo of a monitor"},
    "D2": {"00": "thermal scan", "01": "thermal paper, iPhone", "02": "thermal paper, OnePlus"},
    "_": {"all": "every variant of this source together"},
}


REFUSAL_FILE = "photo_refusal.json"


def _refusal() -> dict:
    """What the cut-offs did on ordinary photographs, read from the run rather than described."""
    try:
        run = _results(REFUSAL_FILE)
    except KeyError:
        run = None
    if not run:
        return {"measured": False,
                "note": "Not checked yet against a set of ordinary non-ECG photographs on this server, so how often "
                        "an everyday picture is wrongly accepted is not known here."}
    card = {"measured": True, "n": run.get("n"), "refused": run.get("refused"),
            "share_refused": run.get("share_refused"), "bar": run.get("bar"), "passes": run.get("passes"),
            "by_code": run.get("by_code"), "wrongly_accepted": len(run.get("accepted") or []),
            "source": run.get("source"), "run_on": run.get("created_at"), "code_commit": run.get("code_commit"),
            "not_claimed": run.get("not_claimed")}
    if run.get("wording"):  # the words a refused photograph reads, measured since 24 Dec 2026
        card["wording"] = run["wording"]
        card["refusals_pass"], card["wording_pass"] = run.get("refusals_pass"), run.get("wording_pass")
    earlier = run.get("earlier_draw") or {}
    if earlier:  # the same pictures as the first run, to show the wording change moved no refusal
        card["earlier_draw"] = {"seed": earlier.get("seed"), "refused": earlier.get("refused"),
                                "by_code": earlier.get("by_code"),
                                "same_code_as_before": earlier.get("same_code_as_before"),
                                "told_it_holds_an_ecg": (earlier.get("wording") or {}).get("told_it_holds_an_ecg"),
                                "compared_with": earlier.get("compared_with")}
    return card


def photo_card() -> dict:
    """The pinned digitiser on the public image database, and the served endpoint end to end."""
    bench = _or_503(BENCH_FILE, "The digitiser's measured results")
    tool = "open-ecg-digitizer"
    runs = [r for r in (bench.get("runs") or []) if (r.get("tool") or {}).get("tool") == tool]
    pinned = (runs[0]["tool"] if runs else {})
    by_source = (bench.get("by_tool_source_variant") or {}).get(tool) or {}

    card = {
        "what": "The digitiser the site serves, measured on the public ECG-Image-Database: how close the signal it "
                "recovers comes to the one the machine recorded. SNR, not a diagnosis.",
        "measure": (bench.get("conventions") or {}).get("snr"),
        "item": (bench.get("conventions") or {}).get("item"),
        "run_on": bench.get("created_at"),
        "code_commit": bench.get("code_commit"),
        "digitiser": {"name": tool, "repo": pinned.get("repo"), "commit": pinned.get("commit"),
                      "licence": "CC BY-SA 4.0", "weights_sha256": pinned.get("weights_sha256")},
        "by_source": {src: {"what": SOURCE_NAMES.get(src),
                            "variants": {variant: {
                                "name": VARIANT_NAMES.get(src, {}).get(variant) or VARIANT_NAMES["_"].get(variant),
                                "n": v.get("n_scored"), "nothing_recovered": v.get("n_no_output"),
                                "failure_rate": v.get("failure_rate"),
                                "snr_db": {k: v["mean_snr"].get(k) for k in ("median", "q25", "q75")}}
                                for variant, v in variants.items()}}
                      for src, variants in by_source.items()},
        "per_lead_snr_db": (bench.get("per_lead_snr") or {}).get(tool),
        "pages_that_failed": bench.get("d2_page_failures"),
        "source": f"ml/results/{BENCH_FILE}",
    }

    try:  # the served endpoint end to end, including our own layout picking and resampling
        e2e = _results(E2E_FILE)
    except KeyError:
        e2e = None
    if e2e:
        card["end_to_end"] = {
            "what": e2e.get("what"),
            "by_kind": {k: {"n": v.get("n"), "median_snr_db": v.get("median_snr_db"),
                            "median_seconds": v.get("median_seconds"), "statuses": v.get("statuses")}
                        for k, v in (e2e.get("by_kind") or {}).items()},
            "refused_for_an_unknown_layout": e2e.get("layout_unknown_refusals"),
            "caveat": "Four records of each kind of picture. Enough to say which kinds are harder, not enough to put "
                      "an interval on any one of them.",
            "source": f"ml/results/{E2E_FILE}",
        }

    from cardiosense_ml.vision import photo

    card["refuses"] = {
        "not_an_ecg_printout": f"fewer than {photo.MIN_ROWS} traced rows spanning "
                               f"{photo.MIN_ROW_WIDTH:.0%} of the page",
        "layout_not_recognised": f"the tool's layout cost above {photo.MAX_LAYOUT_COST} (not raised when the person "
                                 "picked the layout themselves)",
        "unreadable": f"fewer than {photo.MIN_LEADS_READ} leads with at least half their printed window recovered",
        "too_large": f"over {photo.MAX_PIXELS:,} pixels once decoded",
        "measured_on_ordinary_photos": _refusal(),
    }
    card["limits"] = [
        f"Pictures are scaled so the longer side is at most {photo.MAX_SIDE} px before digitising, and the tool works "
        "at 3000 px; a photograph finer than that is not read any more finely.",
        "A lead is scored only over the stretch the page actually printed it for - about 2.5 s per lead on a 3x4 "
        "printout - so these numbers say nothing about the parts of the recording the page never showed.",
        "The database's pictures were made by the people who published it. A phone photo taken in a clinic can be "
        "worse than any of them.",
    ]
    return card


def _card(build, what: str) -> dict:
    """A results file this server has but cannot read as expected is a server problem, not the caller's: say the
    numbers are not available rather than answering 500 with a key name."""
    try:
        return build()
    except HTTPException:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        raise HTTPException(503, f"{what} are not loaded on this server.") from e


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/v1/guide/model")
    def guide_model():
        return _card(guide_card, "CardioBot's measured results")

    @router.get("/v1/image/model")
    def image_model():
        return _card(photo_card, "The digitiser's measured results")

    return router
