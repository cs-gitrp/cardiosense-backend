"""Scoring the printed text we read against an answer key typed from the page by eye.

The plan's bar (A11, 14 Dec 2026) is "OCR reads at least 95% of statement lines correctly on every real printout set
with printed text, against an answer key we type from the images". Everything here is about the word *correctly*.

A line is read correctly if the OCR produced it after lowercasing and collapsing runs of whitespace, and nothing
else: no fuzzy credit, no punctuation forgiveness. Two further figures carry no bar and exist to say which fault
costs what, because "87% correct" on its own tells nobody what to fix:

    read                 the bar
    ignoring_spaces      the same with every space removed from both sides - were the characters right?
    ignoring_letters     the same again with ae/o/a folded - were the Nordic letters the whole problem?

Why that second one matters: PP-OCRv4 tends to run words together on a dense printed header
("Normalelektriskakse"), and the statement dictionary matches on words, so a joined line is a real failure for a
person even though every character of it is right.
"""
from __future__ import annotations

import re

NORDIC = frozenset("æøåÆØÅ")
FOLD = str.maketrans({"æ": "ae", "ø": "o", "å": "a", "Æ": "ae", "Ø": "o", "Å": "a"})
MISSED_ENTIRELY = 0.6   # a closest line worse than this is counted as "not found" rather than "misread"
# An offered line counts as a statement if some key line is within this character error rate of it. A misread
# statement is still a statement: "Hoyre grenblokk" for "Hoyre grenblokk" with an o-slash is the machine's words
# imperfectly read, not the printer's part number. Fixed at 0.3 before the filtering was measured: joined words
# (0.10) and folded Nordic letters (0.13) stay inside it, while "SCHILLERSWITZERLAND Art.No.2.157050" does not.
JUNK_CER = 0.3
# The two halves of the filtering bar, fixed 25 Dec 2026 (ml/tools/measure_ocr_statements.py). They are NOT the 95%
# reading bar: how well a line is read and which lines are shown to a person are judged separately.
FILTER_PRECISION = 0.90
FILTER_MAY_LOSE = 0.05


def norm(s: str) -> str:
    """The only forgiveness the bar allows: case, and runs of whitespace."""
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def nospace(s: str) -> str:
    return re.sub(r"\s+", "", norm(s))


def folded(s: str) -> str:
    return nospace(s).translate(FOLD)


def cer(want: str, got: str) -> float:
    """Character error rate of `got` against `want` (Levenshtein / len(want)); 0.0 is identical."""
    a, b = norm(want), norm(got)
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def score_page(lines: list[str], want: list[str], count_offered: bool = False) -> dict:
    """How much of `want` is in `lines`. With count_offered, also the other direction: what was offered that is not
    on the page at all - the printer's part number shown to a person as if their heart had said it."""
    got = [norm(x) for x in lines]
    seen, no_sp, fold = set(got), {nospace(x) for x in lines}, {folded(x) for x in lines}
    rows = []
    for line in want:
        n = norm(line)
        exact = n in seen
        best = min(got, key=lambda g: cer(n, g)) if got else ""
        d = 0.0 if exact else round(cer(n, best), 3)
        rows.append({"want": line, "read": exact, "closest": None if exact else best, "cer": d,
                     "ignoring_spaces": nospace(line) in no_sp, "ignoring_letters": folded(line) in fold,
                     "missed_entirely": (not exact) and d > MISSED_ENTIRELY,
                     "has_nordic": bool(NORDIC & set(line))})
    read = sum(r["read"] for r in rows)
    out = {
        "lines": len(rows), "read": read, "share": round(read / len(rows), 4) if rows else None,
        "read_ignoring_spaces": sum(r["ignoring_spaces"] for r in rows),
        "read_ignoring_letters": sum(r["ignoring_letters"] for r in rows),
        "missed_entirely": sum(r["missed_entirely"] for r in rows),
        "rows": rows,
    }
    if count_offered:
        # A line carrying a whole key line inside it is the machine's words, not the printer's: the engine
        # sometimes runs two statements into one line ("Sinusrytme Normal elektrisk akse"). That is a reading
        # fault, already counted against recall, and counting it as junk too would charge it twice. Refined on the
        # tune set (records 1-12) on 25 Dec 2026, before the filtering was measured on any unseen page.
        def carries(x: str) -> bool:
            fx = folded(x)
            return any(folded(w) and folded(w) in fx for w in want)

        junk = [x for x in lines
                if not want or (min(cer(w, x) for w in want) > JUNK_CER and not carries(x))]
        out |= {"offered": len(lines), "offered_not_a_statement": len(junk), "junk_shown": junk,
                "offered_is_a_statement": len(lines) - len(junk),
                "precision": round((len(lines) - len(junk)) / len(lines), 4) if lines else None}
    return out


def judge_filter(served: dict, shown: dict) -> dict:
    """The filtering bar, on `by_capture` counts: what was read, and what was then offered to the person.

    Both halves must hold on every capture. Worked from the counts, not the rounded shares, so a capture sitting on
    the line is not decided by the fourth decimal."""
    by = {}
    for v, s in shown.items():
        n, junk, lines = s["offered"], s["offered_not_a_statement"], s["lines"]
        precision = (n - junk) / n if n else None
        lost = (served[v]["read"] - s["read"]) / lines if lines else None
        ok_p = precision is not None and precision >= FILTER_PRECISION - 1e-9
        ok_l = lost is not None and lost <= FILTER_MAY_LOSE + 1e-9
        by[v] = {"precision": None if precision is None else round(precision, 4),
                 "lost": None if lost is None else round(lost, 4),
                 "precision_passes": ok_p, "loss_passes": ok_l, "passes": ok_p and ok_l}
    return {"bar": FILTER_PRECISION, "may_lose": FILTER_MAY_LOSE, "by_capture": by,
            "passes": bool(by) and all(b["passes"] for b in by.values())}


def pooled(pages: list[dict], bar: float) -> dict:
    """Several pages of the same kind, as one figure. A set is judged on its own lines, never on an average of
    averages, so the counts are summed before the share is taken."""
    lines = sum(p["lines"] for p in pages)
    read = sum(p["read"] for p in pages)
    fails = [r for p in pages for r in p["rows"] if not r["read"]]
    nordic = sum(1 for r in fails if r["has_nordic"])
    out = {
        "pages": len(pages), "lines": lines, "read": read,
        "share": round(read / lines, 4) if lines else None,
        "passes": bool(lines and read / lines >= bar),
        "share_ignoring_spaces": round(sum(p["read_ignoring_spaces"] for p in pages) / lines, 4) if lines else None,
        "share_ignoring_letters": round(sum(p["read_ignoring_letters"] for p in pages) / lines, 4) if lines else None,
        "missed_entirely": sum(p["missed_entirely"] for p in pages),
        "failures": len(fails),
        "failures_with_a_nordic_letter": nordic,
        "share_of_failures_with_a_nordic_letter": round(nordic / len(fails), 4) if fails else None,
    }
    offered = [p for p in pages if "offered" in p]
    if offered:
        n = sum(p["offered"] for p in offered)
        junk = sum(p["offered_not_a_statement"] for p in offered)
        out |= {"offered": n, "offered_not_a_statement": junk,
                "precision": round((n - junk) / n, 4) if n else None,
                "share_of_what_is_shown_that_is_not_a_statement": round(junk / n, 4) if n else None,
                "junk_shown": sorted({x for p in offered for x in p.get("junk_shown", [])})}
    return out
