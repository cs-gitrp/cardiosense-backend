"""Locked facts: every number and finding name a person reads in a guide answer must come from the facts.

A port of the website's `src/lib/i18n/locked.ts` (same number pattern, same precision rule, same tests), plus the
placeholder filling the guide uses: the model writes {n1} for a number and {f1} for a finding name, the server puts
the values in, then checks the whole text again so a number the model typed itself cannot slip through.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# a number not glued to a word or another number: "V2" and "aVF" are leads, "12SL" a device name, "3.8" one number
NUM = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)?(?![\w.]*\d)")
PLACEHOLDER = re.compile(r"\{([a-z])(\d{1,3})\}")


def _parse(s: str) -> float:
    return float(s.replace("−", "-").replace(",", "."))


def unknown_numbers(text: str, numbers: list[float] | set[float]) -> list[str]:
    """Every number in the text must equal one of `numbers` at the same or a coarser precision ("0.9" matches 0.94,
    "403" matches 402.97). Returns the ones that do not, in order."""
    out = []
    facts = list(numbers)
    for m in NUM.finditer(text):
        raw = m.group(0)
        v = _parse(raw)
        decimals = len(re.split(r"[.,]", raw)[1]) if re.search(r"[.,]", raw) else 0
        if not any(abs(round(f, decimals) - v) < 1e-9 for f in facts):
            out.append(raw)
    return out


def missing_names(text: str, required: list[str]) -> list[str]:
    """Finding names that must appear exactly (case-insensitive) but do not."""
    low = text.lower()
    return [n for n in required if n.lower() not in low]


@dataclass
class LockCheck:
    ok: bool
    unknown: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def check_locked(text: str, numbers, required_names: list[str] | None = None) -> LockCheck:
    unknown = unknown_numbers(text, numbers)
    missing = missing_names(text, required_names or [])
    return LockCheck(not unknown and not missing, unknown, missing)


@dataclass
class Filled:
    text: str
    used: list[str]          # placeholder keys in order of first use ("n1", "f2", "s1")
    unknown: list[str]       # placeholders the facts do not define


def fill(text: str, values: dict[str, str]) -> Filled:
    """Replace {n1}/{f1}/{s1}/{c1} with their values. Unknown placeholders are kept out of the text and reported."""
    used: list[str] = []
    unknown: list[str] = []

    def sub(m: re.Match) -> str:
        key = f"{m.group(1)}{m.group(2)}"
        if key not in values:
            unknown.append(key)
            return ""
        if key not in used:
            used.append(key)
        return values[key]

    return Filled(PLACEHOLDER.sub(sub, text), used, unknown)
