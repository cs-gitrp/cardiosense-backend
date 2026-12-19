"""Paper ECG translator: machine statements printed on a printout -> plain words (English and Hinglish).

The dictionary is `statements.json` (what each entry holds, and what is and is not checked yet, is written at its
top). Matching, for one printed line:

1. normalise: lower case; "1st"/"2nd"/"3rd" -> first/second/third; "a-v"/"a v" -> av; asterisks, brackets, dashes
   and repeated spaces dropped; then a leading qualifier ("possible", "probable", "consider", "cannot rule out",
   "suggests", "borderline" when followed by more words...) is taken off and reported as the machine's own doubt;
2. exact match of the whole line against every wording;
3. fuzzy match of the whole line (difflib ratio >= FUZZY, for OCR slips such as "Sinus rhythrn");
4. otherwise the line is split at " with ", ";", " and ", "," (in that order) and each part is matched the same way
   ("Sinus rhythm with 1st degree A-V block" -> SINUS_RHYTHM + FIRST_DEGREE_AVB).

A line that matches nothing comes back verbatim with matched = null, so nothing printed is silently dropped.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

FUZZY = 0.86
QUALIFIERS = ("cannot rule out", "can not rule out", "cannot exclude", "consider", "possible", "probable", "probably",
              "suggests", "suspect", "likely", "may be", "rule out", "r/o")


@lru_cache(maxsize=1)
def dictionary() -> dict:
    return json.loads(Path(__file__).with_name("statements.json").read_text(encoding="utf-8"))


def normalise(text: str) -> str:
    t = text.lower()
    t = t.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\b1st\b", "first", t)
    t = re.sub(r"\b2nd\b", "second", t)
    t = re.sub(r"\b3rd\b", "third", t)
    t = re.sub(r"\ba[\s\-.]?v\b", "av", t)
    t = re.sub(r"\bst[\s\-]+t\b", "st-t", t)
    t = t.replace("non-specific", "nonspecific").replace("non specific", "nonspecific")
    t = t.replace("&", " and ")
    t = re.sub(r"[*\[\]{}()#=_|~]+", " ", t)
    t = re.sub(r"^[\s\-.:>]+|[\s\-.:]+$", "", t)
    t = re.sub(r"\s*,\s*", ", ", t)
    return re.sub(r"\s+", " ", t).strip()


def _strip_qualifier(t: str) -> tuple[str, str | None]:
    for q in QUALIFIERS:
        if t.startswith(q + " "):
            return t[len(q) + 1:].strip(" ,:"), q
    return t, None


def _squash(t: str) -> str:
    """Without spaces or hyphens: OCR often drops the spaces of printed text ("PossibleLeft atrial enlargement"), and
    "A-V" / "AV" then differ only by the hyphen."""
    return re.sub(r"[\s,\-]+", "", t)


@lru_cache(maxsize=1)
def _index() -> tuple[dict[str, dict], list[tuple[str, dict]]]:
    exact: dict[str, dict] = {}
    pairs: list[tuple[str, dict]] = []
    for e in dictionary()["entries"]:
        for ph in e["phrases"]:
            n = normalise(ph)
            exact.setdefault(n, e)
            exact.setdefault(_squash(n), e)
            pairs.append((_squash(n), e))
    return exact, pairs


def _match_one(text: str) -> tuple[dict | None, str | None, float]:
    """(entry, qualifier, score) for one piece of text; entry None when nothing is close enough."""
    exact, pairs = _index()
    t = normalise(text)
    if not t:
        return None, None, 0.0
    cands = [(t, None)]
    base, q = _strip_qualifier(t)
    if q:
        cands.append((base, q))
    sq = _squash(t)
    for qq in QUALIFIERS:  # a qualifier glued to the words that follow it
        if q is None and sq.startswith(_squash(qq)) and len(sq) > len(_squash(qq)) + 3:
            cands.append((sq[len(_squash(qq)):], qq))
            break
    for c, qual in cands:
        if c in exact:
            return exact[c], qual, 1.0
        if _squash(c) in exact:
            return exact[_squash(c)], qual, 1.0
    best = (None, None, 0.0)
    for c, qual in cands:
        c = _squash(c)
        for ph, e in pairs:
            if abs(len(ph) - len(c)) > max(6, 0.3 * len(ph)):
                continue
            r = SequenceMatcher(None, c, ph).ratio()
            if r > best[2]:
                best = (e, qual, r)
    return best if best[2] >= FUZZY else (None, None, best[2])


_SPLITS = (r"\s+with\s+", r"\s*;\s*", r"\s+and\s+", r"\s*,\s*")


def _render(entry: dict, qualifier: str | None, score: float, text: str) -> dict:
    d = dictionary()
    ov = entry.get("overrule")
    if ov:
        src = d["overrule_sources"][ov["source"]]
        ov = {**ov, "reference": src["reference"], "reference_status": src["status"]}
    return {"text": text, "matched": entry["code"], "ptbxl": entry.get("ptbxl"),
            "plain": {"en": entry["en"], "hinglish": entry["hinglish"]},
            "machine_unsure": qualifier, "match_score": round(score, 3), "overrule": ov,
            "urgent": bool(entry.get("urgent"))}


def match(text: str) -> dict:
    """One printed line -> {text, matched, ptbxl, plain, machine_unsure, match_score, overrule, urgent, parts}.
    matched is the dictionary code, or None (then plain is None and the line is returned verbatim)."""
    e, q, s = _match_one(text)
    if e is not None:
        return {**_render(e, q, s, text), "parts": []}
    n = normalise(text)
    for pat in _SPLITS:
        pieces = [p for p in re.split(pat, n) if p]
        if len(pieces) < 2:
            continue
        parts = []
        for p in pieces:
            pe, pq, ps = _match_one(p)
            parts.append(_render(pe, pq, ps, p) if pe is not None else
                         {"text": p, "matched": None, "ptbxl": None, "plain": None, "machine_unsure": None,
                          "match_score": round(ps, 3), "overrule": None, "urgent": False})
        if any(p["matched"] for p in parts):
            first = next(p for p in parts if p["matched"])
            return {"text": text, "matched": first["matched"], "ptbxl": first["ptbxl"], "plain": first["plain"],
                    "machine_unsure": first["machine_unsure"], "match_score": first["match_score"],
                    "overrule": first["overrule"], "urgent": any(p["urgent"] for p in parts), "parts": parts}
    # OCR that drops every space ("Sinusrhythmwith1stdegreeA-Vblock") hides the split words: split the squashed text
    # at "with" or ";" and accept it only when EVERY piece is a known statement, so a word merely containing "with"
    # can never produce a match
    sq = _squash(n)
    for sep in ("with", ";"):
        pieces = [p for p in sq.split(sep) if p]
        if len(pieces) < 2:
            continue
        found = [(_match_one(p), p) for p in pieces]
        if all(m[0] is not None for m, _ in found):
            parts = [_render(m[0], m[1], m[2], p) for m, p in found]
            first = parts[0]
            return {"text": text, "matched": first["matched"], "ptbxl": first["ptbxl"], "plain": first["plain"],
                    "machine_unsure": first["machine_unsure"], "match_score": first["match_score"],
                    "overrule": first["overrule"], "urgent": any(p["urgent"] for p in parts), "parts": parts}
    return {"text": text, "matched": None, "ptbxl": None, "plain": None, "machine_unsure": None,
            "match_score": round(s, 3), "overrule": None, "urgent": False, "parts": []}


def looks_like_statement(text: str) -> bool:
    """A line that could be a machine statement (at least two letters-words, not mostly digits)."""
    words = re.findall(r"[A-Za-z]{2,}", text)
    digits = sum(ch.isdigit() for ch in text)
    return len(words) >= 2 and digits <= len(text) * 0.3  # a lone word ("enovo": a misread logo) is not passed on
