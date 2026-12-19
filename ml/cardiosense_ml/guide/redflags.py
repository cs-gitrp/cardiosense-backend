"""Red flags: symptoms that need emergency help now (chest pain, fainting, breathlessness, a heart attack happening).

Checked on every message BEFORE anything else, with rules only (no model call, no network): English, Hinglish and
Devanagari, with loose spellings ("seene me drd", "saas nahi aa rhi", "behosh", "chst pain"). A plainly negated
mention ("no chest pain", "seene mein dard nahi hai") is not a red flag; anything else, including "what if" and past
mentions, gets the emergency answer, which is worded for "if this is happening now".
"""
from __future__ import annotations

import re
from dataclasses import dataclass


def _squeeze(text: str) -> str:
    """Lower case, letters repeated for emphasis or by loose spelling collapsed to one ("seeene" -> "sene",
    "saans" -> "sans", "chhaati" -> "chhati" -> "chati"), punctuation to spaces."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"([a-z])\1+", r"\1", t)
    t = t.replace("chh", "ch")
    t = re.sub(r"[,.;:!?()]+", " | ", t)  # clause boundaries stay visible: a negation never reaches past them
    t = re.sub(r"[^\w'|\u0900-\u097f]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return f" {t} "


IN = r"(?:me|mein|mai|men|m|mai|main|par|pe)?"
PAIN = r"(?:pain\w*|pian|discomfort|pn|hurt\w*|ache\w*|aching|tight\w*|presure|pressure|heavy|heavines|squez\w*|squeez\w*|burn\w*|dard|drd|dukh\w*|jalan|bhari\w*|dabav|dbav|dabaw|chubhan)"
CHEST = r"(?:chest|chst|ches|chet|cheast|chesst)"
SEENA = r"(?:sena|sene|seny|sine|sina|seina|chati|chatti|chaati|chhati|dil|heart|hart)"
FAINT = (r"(?:faint\w*|fainted|pas+ed out|pas+ out|pasing out|black\s?out|blacked out|colaps\w*|unconscious\w*|"
         r"behos\w*|behosh\w*|bahosh\w*|behoshi|beho?shi|gir gay\w*|gir pad\w*|gir gya|hosh (?:nahi|nhi|kho)\w*)")
BREATH = (r"(?:breath\w* (?:dificult\w*|problem\w*|trouble|isue\w*)|(?:sans|sas|swas|shwas) (?:ruk|rok|band)\w*|"
          r"(?:can'?t|cant|can ?not|canot|couldn'?t|could not|unable to|not able to|dificult\w*|dificulty|trouble|hard to|strugl\w* to|strugling)"
          r"\s+(?:\w+\s+)?breath\w*|short\w* of breath|breathles\w*|out of breath|gasping|sufocat\w*|choking|"
          r"(?:sans|sas|swas|shwas|sanse)\s+(?:\w+\s+)?(?:nahi|nhi|nai|ni|na)\s+(?:a|aa|aa?y|le|l)\w*|"
          r"(?:sans|sas|swas|shwas)\s+(?:fo|fu|pho|phu)l\w*|"
          r"(?:sans|sas|swas|shwas)\s+(?:lene|leney|lena)\s+(?:me|mein|mai|m)?\s*(?:dik+at|dikat|takl\w*|problem|pareshani|muskil|mushkil)|"
          r"dam\s+(?:ghut|gut)\w*|ghutan)")
# written in the squeezed form _squeeze produces ("attack" -> "atack", "aa raha" -> "a raha")
ATTACK_NOW = (r"(?:having an? (?:heart )?atack|heart atack (?:ho raha|ho rha|ho rahi|a raha|a rha|right now|now|abhi)|"
              r"(?:i think|maybe|mujhe lagta) (?:i'm|i am|hai)? ?having|atack (?:a|ho) (?:raha|rha|gaya|gya)|"
              r"dil ka daura (?:pad|a))")

PATTERNS = [
    ("chest_pain", re.compile(rf"{CHEST}\s+(?:\w+\s+)?{PAIN}|(?:heavy|tight|painful|burning|sore|aching|hurting)\s+{CHEST}(?=\s)|"
                              rf"{PAIN}\s+(?:in|on|at)\s+(?:my\s+|the\s+)?{CHEST}|"
                              rf"(?<=\s){SEENA}\s+{IN}\s*(?:\w+\s+){{0,2}}{PAIN}|"
                              rf"(?:{PAIN})\s+(?:\w+\s+){{0,4}}(?:left arm|jaw|jabde)|(?:left arm|jaw) (?:and|or|aur) (?:jaw|left arm|neck)|"
                              rf"(?<=\s)cp(?=\s+(?:since|from|ho|hai|h|for|and|with|aur|\|))|"
                              rf"(?<=\s)(?:dard|drd|dukh|pain|jalan)\s+(?:\w+\s+){{0,3}}(?:sena|sene|seny|sine|sina|chati|chest)(?=\s)")),
    ("fainting", re.compile(rf"(?<=\s){FAINT}")),
    ("breathless", re.compile(BREATH)),
    ("heart_attack_now", re.compile(ATTACK_NOW)),
]
DEVANAGARI = [
    ("chest_pain", re.compile(r"(?:सीन|सिन|छाती|दिल)\S*\s*(?:में|मे)?\s*(?:\S+\s+){0,2}(?:दर्द|दबाव|जलन|भारीपन)")),
    ("fainting", re.compile(r"बेहोश|होश\s*(?:खो|नहीं)|गिर\s*(?:गया|गई|गयी|पड़ा|पड़ी)")),
    ("breathless", re.compile(r"(?:सांस|साँस|श्वास)\S*\s*(?:नहीं|नही|फूल|रुक|लेने\s*में\s*(?:दिक्कत|तकलीफ))")),
]
# a negation counts only right before the symptom, with at most filler words between ("I don't have any chest
# pain"), never across a clause ("no fever, but chest pain now", "without warning I passed out")
NEG_BEFORE = re.compile(r"(?:^|\s)(?:no|not|never|without|dont|don't|do not|didn't|did not|haven't|have not|zero|koi)\s+"
                        r"(?:(?:any|a|the|have|having|had|get|getting|got|felt|feel|feeling|real|ever|experienced)\s+){0,2}$")
# "dard nahi hai" negates; "dard nahi ja raha" (won't go away) does not
NEG_AFTER = re.compile(r"^\s*(?:\w+\s+)?(?:nahi|nhi|nai|ni|nahin|na)(?!\s+(?:ja|jaa|ruk|rook|ho rha kam|ho raha kam|ja rha|ja raha))(?:\s|$)")
NEG_DEVANAGARI = re.compile(r"^\s*(?:नहीं|नही)\s*(?:है|हुआ|हो)")


@dataclass
class RedFlag:
    kind: str
    match: str


def check(text: str) -> RedFlag | None:
    """The first un-negated red flag in the message, or None."""
    t = _squeeze(text)
    for kind, rx in PATTERNS:
        for m in rx.finditer(t):
            before, after = t[: m.start()], t[m.end():]
            before = re.split(r"\||\sbut\s|\slekin\s|\smagar\s|\showever\s", before)[-1]
            after = after.split("|")[0]
            negated = bool(NEG_BEFORE.search(" " + before[-40:]))
            if kind in ("chest_pain", "fainting") and NEG_AFTER.match(after):
                negated = True
            if not negated:
                return RedFlag(kind, m.group(0).strip())
    for kind, rx in DEVANAGARI:
        for m in rx.finditer(text):
            if not NEG_DEVANAGARI.match(text[m.end():]):
                return RedFlag(kind, m.group(0).strip())
    return None


EMERGENCY = {
    "en": ("If you have chest pain, trouble breathing or have fainted, and it is happening now or has just happened: "
           "call 112 now (India's emergency number) or go to the nearest emergency department. Don't wait to see if "
           "it passes, and don't drive yourself; keep someone with you. Your ECG reading cannot tell whether this is "
           "an emergency: only a doctor who sees you can. When you are safe, I can go through your reading with you."),
    "hinglish": ("Agar abhi seene mein dard hai, saans lene mein dikkat hai ya aap behosh hue the, aur yeh abhi ho raha "
                 "hai ya abhi hua hai: turant 112 call karein (India ka emergency number) ya sabse paas ke emergency "
                 "department jaayein. Rukiye mat ki apne aap theek ho jaayega, aur khud gaadi na chalayein; kisi ko "
                 "saath rakhein. Aapki ECG reading yeh nahi bata sakti ki yeh emergency hai ya nahi: sirf aapko dekhne "
                 "wala doctor bata sakta hai. Jab aap safe hon, main aapki reading aapke saath samjha sakta hoon."),
}
SAFE_CHIP = {"en": "I'm safe now, explain my reading", "hinglish": "Main ab safe hoon, meri reading samjhaayein"}
