"""What the guide may quote: the website's findings library and habits (a JSON snapshot, see export_library.mjs),
the guide's glossary of measurements and calls, and the served models' cards (ml/registry/*/bundle.json)."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
REGISTRY = Path(__file__).resolve().parents[2] / "registry"
# the bundles the API serves (api/main.py), best first
SERVED_BUNDLES = ("ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1", "ptbxl71-combined-wander-v1",
                  "ptbxl71-light-wander-v1")

# everyday words people use for a statement, in English and Hinglish (matched as whole words, lower case);
# the statement code and its full name are always aliases too
ALIASES: dict[str, list[str]] = {
    "NORM": ["normal ecg", "normal ekg", "normal report"],
    "SR": ["sinus rhythm", "sinus", "normal rhythm"],
    "AFIB": ["afib", "a fib", "a-fib", "af", "atrial fibrillation", "fibrillation"],
    "AFLT": ["flutter", "atrial flutter"],
    "STACH": ["tachycardia", "fast heart", "fast heartbeat", "tez dhadkan", "dhadkan tez"],
    "SBRAD": ["bradycardia", "slow heart", "slow heartbeat", "dheemi dhadkan", "dhadkan dheemi"],
    "SARRH": ["sinus arrhythmia"],
    "PVC": ["pvc", "pvcs", "extra beat", "extra beats", "skipped beat", "skipped beats", "ectopic"],
    "PAC": ["pac", "pacs", "early beat", "early beats"],
    "CRBBB": ["rbbb", "right bundle", "right bundle branch block", "right bundle block"],
    "CLBBB": ["lbbb", "left bundle", "left bundle branch block", "left bundle block"],
    "IRBBB": ["incomplete rbbb", "incomplete right bundle"],
    "ILBBB": ["incomplete lbbb", "incomplete left bundle"],
    "1AVB": ["first degree", "1st degree", "first-degree", "av block", "heart block"],
    "2AVB": ["second degree", "2nd degree", "second-degree"],
    "3AVB": ["third degree", "3rd degree", "complete heart block"],
    "LVH": ["lvh", "thick heart wall", "thickened heart wall", "thick wall", "hypertrophy", "enlarged heart",
            "bada dil", "dil bada", "moti deewar"],
    "RVH": ["rvh", "right ventricular hypertrophy"],
    "LNGQT": ["long qt", "lambi qt"],
    "PACE": ["pacemaker", "paced", "pacing"],
    "WPW": ["wpw", "wolff", "pre-excitation", "preexcitation"],
    "ISC_": ["ischemia", "ischaemia", "ischemic", "reduced blood flow", "blood supply", "khoon ki supply"],
    "LAFB": ["lafb", "left anterior fascicular"],
    "LPFB": ["lpfb", "left posterior fascicular"],
    "IVCD": ["ivcd", "conduction delay"],
    "LAO/LAE": ["left atrial", "lae", "left atrium"],
    "RAO/RAE": ["right atrial", "rae", "right atrium"],
    "LVOLT": ["low voltage"],
    "HVOLT": ["high voltage"],
    "DIG": ["digoxin", "digitalis"],
    "EL": ["electrolyte", "potassium", "calcium"],
}
# "heart attack" and friends point at every infarction / injury statement
MI_WORDS = ["heart attack", "heart attacks", "infarction", "infarct", "mi", "dil ka daura"]
# statement codes that are everyday words: never matched as codes ("at a slow pace", "dig into")
COMMON_WORD_CODES = {"pace", "dig", "el", "sr", "norm"}


def norm_text(s: str) -> str:
    """Lower case, punctuation to spaces, single spaces: the form aliases are matched in."""
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^\w'/+\-ऀ-ॿ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return f" {s} "


@lru_cache(maxsize=1)
def snapshot() -> dict:
    return json.loads((DATA / "library.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def glossary() -> list[dict]:
    return json.loads((DATA / "glossary.json").read_text(encoding="utf-8"))["terms"]


@lru_cache(maxsize=1)
def site() -> dict:
    """{"pages": what the website's pages do, "topics": general heart questions with their own sources}."""
    return json.loads((DATA / "site.json").read_text(encoding="utf-8"))


def slug_of(code: str) -> str:
    """The website's atlas slug for a statement ("LAO/LAE" -> "lao-lae"), as src/lib/cardiosense/findings/slug.ts."""
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9-]", "", re.sub(r"[/(]", "-", code.lower()))).strip("-")


def site_page(path) -> dict | None:
    """The page a person is on, as {"entry": ..., "code": a statement or None}, or None. The path comes from the browser:
    it only selects one of our own entries, its text is never used."""
    if not isinstance(path, str) or not re.fullmatch(r"/[\w\-/]{0,79}", path):
        return None
    path = path.rstrip("/") or "/"
    pages = {}
    for e in site()["pages"]:
        pages.setdefault(e["path"], e)
    if path in pages:
        return {"entry": pages[path], "code": None}
    parent, _, last = path.rpartition("/")
    if parent in ("/learn", "/evidence"):
        code = next((c for c in findings() if slug_of(c) == last.lower()), None)
        return {"entry": pages[parent], "code": code} if code else None
    for prefix, at in (("/my-heart/watch/", "/my-heart/watch"), ("/my-heart/r/", "/my-heart")):
        if path.startswith(prefix):
            return {"entry": pages[at], "code": None}
    return None


@lru_cache(maxsize=1)
def findings() -> dict[str, dict]:
    return {f["code"]: f for f in snapshot()["findings"]}


@lru_cache(maxsize=8)
def bundle(name: str) -> dict | None:
    p = REGISTRY / name / "bundle.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def statement_names() -> dict[str, str]:
    """Code -> the statement's name as the served model card spells it (the locked finding name)."""
    names: dict[str, str] = {}
    for b in SERVED_BUNDLES:
        card = bundle(b)
        for s in (card or {}).get("statements", []):
            names.setdefault(s["code"], s["name"])
    for code in findings():
        names.setdefault(code, code)
    return names


def name_of(code: str) -> str:
    return statement_names().get(code, code)


@lru_cache(maxsize=1)
def alias_table() -> list[tuple[str, str]]:
    """(alias, code), longest alias first, so "incomplete right bundle" wins over "right bundle"."""
    rows: list[tuple[str, str]] = []
    for code in findings():
        if code.lower().rstrip("_") not in COMMON_WORD_CODES:
            rows.append((code.lower().rstrip("_"), code))
        rows.append((name_of(code).lower(), code))
        rows += [(a, code) for a in ALIASES.get(code, [])]
    rows = [(a, c) for a, c in rows if len(a) >= 2]
    return sorted(set(rows), key=lambda r: -len(r[0]))


def mi_codes() -> list[str]:
    return [c for c in findings() if "MI" in c or c.startswith("INJ")]


@lru_cache(maxsize=1)
def _alias_patterns() -> tuple[list[tuple[re.Pattern, str]], re.Pattern]:
    """alias_table() and MI_WORDS compiled once: several hundred patterns overflow Python's own regex cache."""
    return ([(re.compile(rf"(?<=[\s/]){re.escape(a)}(?=[\s/])"), code) for a, code in alias_table()],
            re.compile(rf"(?<=\s)(?:{'|'.join(map(re.escape, MI_WORDS))})(?=\s)"))


def mentioned_codes(text: str) -> list[str]:
    """Statements a message names (by code, full name or an everyday word), in order of appearance."""
    t = norm_text(text)
    hits: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    aliases, mi = _alias_patterns()
    for rx, code in aliases:
        for m in rx.finditer(t):
            span = (m.start(), m.end())
            if any(s < span[1] and span[0] < e for s, e in taken):
                continue
            taken.append(span)
            hits.append((m.start(), code))
    if mi.search(t):
        hits += [(10_000, c) for c in mi_codes()]
    out: list[str] = []
    for _, c in sorted(hits):
        if c not in out:
            out.append(c)
    return out


def source(sid: str) -> dict | None:
    return snapshot()["sources"].get(sid)


def habit_source(sid: str) -> dict | None:
    return snapshot()["habit_sources"].get(sid)


def fill_slots(text: str, slots: dict[str, str]) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: slots.get(m.group(1), m.group(0)), text)
