"""Write the guide's red-flag rules as JSON for the website, so a symptom typed into My heart (offline, never sent to
a server) is checked by exactly the same rules as a message to the guide.

  python ml/tools/export_redflags.py <website>/src/lib/keep

Writes redflags.json (the patterns, in a form JavaScript accepts) and redflags.cases.json (phrases with this module's
verdict, which the website's tests must reproduce). Run it again whenever guide/redflags.py changes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiosense_ml.guide import redflags as R  # noqa: E402

NOTES = [
    "chest pain", "Chest pain after climbing stairs", "CHEST PAIN!!!", "chst pain since morning", "pain in my chest",
    "tightness in chest", "heavy chest, sweating", "my heart hurts", "no chest pain", "I don't have any chest pain",
    "no fever, but chest pain now", "without warning I passed out", "fainted in the kitchen", "blacked out for a second",
    "did not faint", "never fainted", "short of breath", "breathless on the stairs", "can't breathe", "cannot breathe properly",
    "difficulty breathing at night", "pain going to my left arm", "jaw and left arm ache", "I think I'm having a heart attack",
    "after climbing stairs, lasted five minutes", "felt fine", "palpitations for ten minutes", "skipped beats after coffee",
    "dizzy when standing up", "ate too much, acidity", "back pain", "leg pain after running", "knee pain", "headache",
    "pressure at work", "blood pressure 120/80", "heart rate was high", "resting, no symptoms", "", "   ", "?", "112",
    "seene me dard", "seene mein dard nahi hai", "saans nahi aa rahi", "behosh ho gaya", "chakkar aaya", "सीने में दर्द",
    "सीने में दर्द नहीं है", "बेहोश हो गया", "सांस नहीं आ रही", "थकान", "chest pain nahi ja raha", "cp since morning",
    "tired but no chest pain", "chest was fine, then pain in chest at night", "a tight deadline", "burning in my chest after food",
    "collapsed at the gym", "gasping for air", "breath smelled bad", "I cannot breathe", "couldn't breathe last night",
    "I could not breathe", "my chest is heavy", "tight chest", "burning chest since lunch", "my father had a heart attack in 2010",
]


def js(source: str) -> str:
    """Python's regex source -> the same rule for `new RegExp(source, "gu")`: no lookbehind (older Safari cannot parse
    it; the caller drops the leading space it stood for), and \\w as Python means it for text (any letter or digit)."""
    out = source.replace(r"(?<=\s)", r"\s").replace(r"\w", r"[\p{L}\p{N}_]")
    assert "(?<" not in out, out
    return out


def questions() -> list[str]:
    path = Path(R.__file__).parent / "eval" / "questions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = []
    for r in rows:
        texts += [v for v in ([r.get("question")] + [m.get("content") for m in r.get("messages", [])
                                                       if m.get("role") == "user"]) if v]
    return texts


def main(out: Path) -> None:
    rules = {"source": "cardiosense-backend ml/cardiosense_ml/guide/redflags.py (ml/tools/export_redflags.py)",
             "patterns": [[k, js(rx.pattern)] for k, rx in R.PATTERNS],
             "devanagari": [[k, js(rx.pattern)] for k, rx in R.DEVANAGARI],
             "neg_before": js(R.NEG_BEFORE.pattern), "neg_after": js(R.NEG_AFTER.pattern),
             "neg_devanagari": js(R.NEG_DEVANAGARI.pattern)}
    (out / "redflags.json").write_text(json.dumps(rules, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cases = []
    for text in dict.fromkeys(NOTES + questions()):
        hit = R.check(text)
        cases.append([text, hit.kind if hit else None])
    (out / "redflags.cases.json").write_text(json.dumps(cases, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(cases), "cases,", sum(1 for c in cases if c[1]), "red flags")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
