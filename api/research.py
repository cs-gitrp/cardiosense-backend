"""The research desk: what was asked, the rule fixed before the answer, and the numbers read from the results files.

  GET /v1/research   the register, every figure resolved, plus the findings log

The register (cardiosense_ml/research/experiments.json) holds no numbers. Each figure is a pointer like
"lead_reversal.json:test.caught_LA-RA", read from ml/results when this answers, so a number exists once and cannot
drift from the file that produced it. A pointer that no longer resolves comes back as {"value": null, "missing": true}:
the card keeps its place without that figure, and the test over the register fails, which is where a broken pointer
should be noticed.

What is NOT mechanical, and the page says so: the question, the rule and the one-line result are written by hand from
each protocol. `rule_source` names the file the rule is quoted from so a reader can check the quote.

Failures stay in the register for good - the generative twin, wander training, the reversal tie-break and the Paper 1
pilot all have cards. A research page that only showed what worked would be advertising.
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "ml" / "cardiosense_ml" / "research" / "experiments.json"
RESULTS = Path(os.environ.get("CARDIOSENSE_RESULTS", ROOT / "ml" / "results"))
FINDINGS = ROOT / "ml" / "FINDINGS.md"

TRANSCRIBED = ("The question, the rule and the result line are written by hand from each protocol; the rule is quoted "
               "from the file named in rule_source, and every number is read from its results file.")


@lru_cache(maxsize=1)
def register() -> dict:
    if not REGISTER.exists():
        raise KeyError("experiments.json")
    return json.loads(REGISTER.read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def _results_file(name: str) -> dict | None:
    f = RESULTS / name
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None


# What a figure IS, taken from the results file's own name for it, so a reader - or a page formatting it - never
# has to guess whether 0.9908 means 99% of the time or the number 0.9908. Three of this register's figures have
# carried a label that said the opposite of the number it pointed at, and each was found by a person re-reading
# rather than by a test (ml/FINDINGS.md, 25 Dec 2026).
#
# A number between 0 and 1 does not say which it is, so the names are listed, each checked against the code that wrote
# it. SHARES are so many out of so many; SCORES are not a share of anything (an AUC, a correlation, a width on the
# probability scale). A name in neither list is served as a score, and the test over the register fails until someone
# has looked it up. Until 28 Dec 2026 the unlisted ones were quietly called scores, and fifteen shares were among them.
SHARES = {"rate", "precision", "coverage", "layout_accuracy", "gate_agreement", "false_alarms", "caught_la-ra",
          "caught_ra-ll", "right", "wrong", "missed", "ambiguous", "tie_break_right", "images_within_1mm",
          "points_within_1mm"}
SCORES = {"served", "candidate", "clean_macro_auc", "harm_auc", "spearman", "median_width"}


def _kind(leaf: str, value) -> str:
    low = leaf.lower()
    if isinstance(value, bool):
        return "flag"
    if "share" in low or low.startswith(("pct_", "percent")) or low.endswith(("_rate", "_fraction")):
        return "share"
    if isinstance(value, int):
        return "count"
    if low in SHARES and 0.0 <= value <= 1.0:
        return "share"
    if low in SCORES:
        return "score"
    if any(u in low for u in ("_mm", "_db", "_ms", "_bpm", "_seconds", "_deg")):
        return "measurement"
    if isinstance(value, float) and 0.0 <= value <= 1.0:
        return "score"          # not listed above: see the note there
    return "measurement"


def resolve(pointer: str) -> dict:
    """"file.json:a.b.0.c" -> {"value", "kind", "from", "at"}, or {"value": None, "missing": True} if absent.

    `kind` is one of share, count, score, measurement or flag - read from the results file's own key, not guessed
    from the label, so that a label and the figure it names can be checked against each other.
    """
    name, _, path = pointer.partition(":")
    at = {"from": f"ml/results/{name}", "at": path}
    node = _results_file(name)
    if node is None:
        return {"value": None, "missing": True, **at}
    for step in (p for p in path.split(".") if p):
        if isinstance(node, dict) and step in node:
            node = node[step]
        elif isinstance(node, list) and step.lstrip("-").isdigit() and -len(node) <= int(step) < len(node):
            node = node[int(step)]
        else:
            return {"value": None, "missing": True, **at}
    if isinstance(node, (dict, list)):
        return {"value": None, "missing": True, **at}   # a pointer must name one figure, not a branch
    leaf = next((p for p in reversed(path.split(".")) if p and not p.lstrip("-").isdigit()), "")
    return {"value": node, "kind": _kind(leaf, node), **at}


def figures(experiment: dict) -> dict:
    """Every figure of one experiment, resolved. A bar is the same kind of number as the figure it judges, which its own
    name in the file ("bar", "needs") cannot say, so the register names that figure and the bar takes its kind. The
    labels it judges travel with it as `bar_for`."""
    out = {label: resolve(p) for label, p in (experiment.get("numbers") or {}).items()}
    for bar, judged in (experiment.get("bars") or {}).items():
        out[bar]["bar_for"] = judged
        if not out[bar].get("missing") and not out[judged[0]].get("missing"):
            out[bar]["kind"] = out[judged[0]]["kind"]
    return out


def _commit() -> str | None:
    build = ROOT / "ml" / "cardiosense_ml" / "BUILD"
    if build.exists():
        return build.read_text(encoding="utf-8").strip() or None
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def desk() -> dict:
    try:
        reg = register()
    except KeyError:
        raise HTTPException(503, "The research register is not on this server.") from None

    experiments = []
    for e in reg["experiments"]:
        experiments.append({**{k: v for k, v in e.items() if k not in ("numbers", "bars")}, "numbers": figures(e)})
    findings = FINDINGS.read_text(encoding="utf-8") if FINDINGS.exists() else None
    return {
        "commit": _commit(),
        "experiments": experiments,
        "findings": findings,
        "findings_entries": findings.count("\n## ") + findings.startswith("## ") if findings else 0,
        "how_this_is_made": TRANSCRIBED,
        "note": reg.get("note"),
    }


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/v1/research")
    def research():
        return desk()

    return router
