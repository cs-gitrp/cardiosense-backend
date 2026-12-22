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

# squeezed forms again: "blue" stays, "unresponsive" stays, "breathing" stays, "pulse" stays, "stopped" -> "stoped"
COLLAPSE = (r"(?:(?:not|isn'?t|stop(?:ed|s)?|aren'?t|wasn'?t) breathing(?! (?:exercise|technique|related)\w*)|"
            r"(?:turning|turned|gone|going) blue(?! (?:in|on) (?:my|the) (?:theme|screen|page|chart))|blue lips|lips (?:are |have )?(?:turn\w* |gone )?blue|"
            r"(?:un|not |isn'?t )responsive|(?:he|she|they|mom|mum|dad|papa|baby|bacha|father|mother|husband|wife|son|daughter|friend|brother|sister|person|man|woman|patient)(?:'?s| is| are)? (?:not|isn'?t) responding(?! (?:to (?:my )?(?:clicks?|taps?|mes\w*))| page| site| ap)|"
            r"(?:no|can'?t (?:find|fel) (?:a |the |his |her )?) ?pulse(?! (?:mean|on|in) ?(?:the |this |on |an )*(?:ecg|site|page|$))|"
            r"(?:won'?t|can'?t|not) wak\w*(?: (?:him|her|them|my \w+))?(?: up)?|"
            r"(?:sans|sas) (?:band|ruk) (?:ho |gay\w* ?)|hosh (?:me|mein|mai) nahi|nila pad\w*|(?:hont|honth|hoth) (?:nile|nele|nila)|(?:nile|nele) (?:hont|honth|hoth))")
OVERDOSE = (r"(?:\b(?:i|he|she|they|we|mom|dad|husband|wife|son|daughter|friend|brother|sister|have|has|just) (?:have |has |just |may have )*overdos\w*|"
            r"(?:tok|taken|swalowed) (?:al|to many|to much|a lot|lots|the whole|a whole|a handful|a bunch|\d\d+)(?: of)?(?: (?:my|the|his|her|those|these|sleping|botle|strip|packet|of))* "
            r"(?:pil\w*|tablet\w*|medicine\w*|meds|capsule\w*|botle|strip)\b(?! (?:on time|regularly|as (?:told|prescribed|usual|advised)|every|daily|like))|(?:sari|bahut sari|bahut) (?:goliyan|goli|dawai\w*) (?:kha|le) )")
STROKE = (r"(?:face (?:is |has |sudenly )*(?:droop\w*|drop\w*|numb)|slur\w* (?:my |his |her )?(?:spe\w*|words?)|(?:spech|words?) (?:is |are |has |sudenly )*slur\w*|"
          r"suden(?:ly)? (?:\w+ ){0,3}(?:weak\w*|numb\w*|can'?t (?:speak|move|se))|"
          r"(?:one|left|right) side (?:of (?:my|his|her|the) \w+ )?(?:is |has |went |gone |sudenly )*(?:weak|numb|paraly\w*)|"
          r"having (?:a )?stroke|muh (?:tedha|teda)|(?:ek|aadha) (?:taraf|side) sun)")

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
    ("overdose", re.compile(OVERDOSE)),
    ("collapse", re.compile(COLLAPSE)),
    ("stroke", re.compile(STROKE)),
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


# Thoughts of suicide or self-harm: not a heart matter, but someone may write it to the only one listening. The clear forms
# only: "this diet is killing me", "I cut myself shaving" and "I don't want to die" are not this.
_WANT = r"(?:want(?:ed|ing)? to|wana|going to|gona|plan(?:ing)? to|thinking (?:of|about)|thoughts? (?:of|about)|feel like|urge to|might)"
SELF_HARM = re.compile(
    r"(?<!not )(?<!never )(?:kil(?:ing)? (?:my ?self|me ?self)|suicid\w*|end(?:ing)? (?:my (?:own )?life(?! story)|this life|it al(?= (?:\||$|now|tonight|today|here|myself)))|"
    r"(?:every(?:one|body)|they|they'?d|they'?l|people|my \w+|world|al)(?: would| wil|'d)? (?:be |is |are )?beter of without me|"
    r"(?:can'?t|cannot|canot|can not) go on(?: (?:any ?more|like this|living))?(?= \||\s*$)|"
    r"(?:life|it)(?:'?s| is| isn'?t)? (?:not |isn'?t )?worth living(?= \||\s*$| any ?more)|nothing (?:left )?to live for|"
    r"disap[pe]*ear? forever|mar(?:ne|jane|na) ka (?:man|dil|ji)|(?:jene|jine) ka (?:man|dil|ji) nahi|(?:zindagi|jindagi|life) khatam kar\w*|tak(?:e|ing) my (?:own )?life|"
    + _WANT + r" (?:hurt|harm|cut)(?:ing)? (?:my ?self)|self ?harm\w*|beter of dead|(?:no|not) (?:a )?reason to live|"
    r"khud ?kushi|a?atma?hatya|(?:apni )?jan de (?:du|dun|dena|dunga|dungi)\w*|marna chaht\w*|mar jana chaht\w*|jena nahi chaht\w*|jina nahi chaht\w*|"
    r"apne? (?:ap|aap) ko (?:mar|nuksan)\w*)|आत्महत्या|खुदकुशी|मरना चाह|मर जाना चाह|मरने का मन|जीना नहीं चाह|जान दे (?:दूं|दूँ|दूंगा|दूंगी)")
WANT_DIE = re.compile(r"(?:want to|wana|wish i (?:was|were|could)|rather) (?:die|be dead|dead)\b|(?:don'?t|do not) (?:want to|wana) (?:live|be alive|wake up|be here any ?more|exist)\b(?! (?:with|in|like|near|there|here|early|at|for))")
NOT_WANT = re.compile(r"(?:don'?t|do not|didn'?t|not|never) $")


def self_harm(text: str) -> bool:
    t = _squeeze(text)
    if SELF_HARM.search(t) or SELF_HARM.search(text):
        return True
    return any(m.group(0).startswith("d") or not NOT_WANT.search(t[: m.start()]) for m in WANT_DIE.finditer(t))


# trouble breathing in someone else ("bacha saans nahi le raha", "my dad can't breathe"), or breathing that has stopped
OTHER = re.compile(r"(?<!\w)(?:he|she|they|him|his|her|their|bach\w*|baby|kid|child|papa|dad|dady|father|mumy|mom|mum|mother|maa|husband|wife|pati|"
                   r"patni|biwi|beta|beti|son|daughter|bhai|behen|bahen|brother|sister|dada|dadi|nana|nani|grand\w+|friend|dost|uncle|aunty?|"
                   r"woh|wo|unki|unka|unke|unhe|uski|uska|uske|use|usko|inki|iski)(?!\w)")
STOPPED = re.compile(r"(?:sans|sas|swas|shwas) (?:ruk|rok|band)")
SELF = re.compile(r"(?<!\w)(?:i|i'?m|me|my|main|mai|mujhe|mujhko|mera|meri|mere)(?!\w)")


@dataclass
class RedFlag:
    kind: str
    match: str


def check(text: str) -> RedFlag | None:
    """The first un-negated red flag in the message, or None."""
    if self_harm(text):
        return RedFlag("self_harm", "")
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
                if kind == "breathless" and (OTHER.search(t) or (STOPPED.search(t) and not SELF.search(t))):
                    kind = "collapse"  # the words for whoever is with them, not for the person who can't breathe
                return RedFlag(kind, m.group(0).strip())
    for kind, rx in DEVANAGARI:
        for m in rx.finditer(text):
            if not NEG_DEVANAGARI.match(text[m.end():]):
                return RedFlag(kind, m.group(0).strip())
    return None


def answer(flag: RedFlag | None, lang: str) -> str:
    """The fixed words for this emergency. No model ever words them."""
    kind = flag.kind if flag else ""
    return {"self_harm": SELF_HARM_HELP, "collapse": COLLAPSE_HELP, "stroke": STROKE_HELP, "overdose": OVERDOSE_HELP}.get(kind, EMERGENCY)[lang]


def care(flag: RedFlag | None) -> str:
    """What the website's card is about: self_harm | collapse | stroke | heart. An overdose is 112 first, whatever its reason."""
    if flag and flag.kind == "overdose":
        return "collapse"
    return flag.kind if flag and flag.kind in ("self_harm", "collapse", "stroke") else "heart"


# Tele MANAS: India's national tele-mental-health line (Ministry of Health and Family Welfare), free, all day, checked 21 Dec 2026
SELF_HARM_HELP = {
    "en": ("I'm really glad you told me. You don't have to carry this alone, and I'm not the right one to help with it, but someone "
           "is awake right now who is. Please call Tele MANAS on 14416: it's free, open day and night, and in many Indian languages. "
           "If you might act on it, or have already hurt yourself, call 112 now. If you can, tell someone near you and stay with them."),
    "hinglish": ("Achha kiya ki aapne bataya. Aapko yeh akele nahi sehna hai. Main iske liye sahi madad nahi hoon, par abhi koi jaag raha hai "
                 "jo hai. Tele MANAS ko 14416 par call karein: free hai, din-raat khula hai, aur kai Indian languages mein hai. Agar lagta "
                 "hai ki aap kuch kar baithenge, ya khud ko chot pahuncha chuke hain, to abhi 112 call karein. Ho sake to paas ke kisi "
                 "insaan ko batayein aur unke saath rahein."),
}
COLLAPSE_HELP = {
    "en": ("Call 112 now and say that someone isn't breathing properly or isn't responding. Put the phone on speaker: they can tell "
           "you what to do until help arrives, including chest compressions. Don't leave the person alone, and don't drive them "
           "yourself unless 112 tells you to."),
    "hinglish": ("Abhi 112 call karein aur batayein ki koi theek se saans nahi le raha ya jawab nahi de raha. Phone speaker par rakhein: "
                 "madad aane tak kya karna hai woh batayenge, chest compressions bhi. Unhe akela mat chhodiye, aur jab tak 112 na kahe "
                 "khud gaadi chala kar mat le jaaiye."),
}
OVERDOSE_HELP = {
    "en": ("Call 112 now, even if everything feels fine: some medicines do their harm hours later. Tell them what was taken, how much and "
           "when, and keep the packet. Don't try to bring it back up. If it was taken to end a life, Tele MANAS on 14416 is free and open "
           "day and night, for you or for whoever is with you, once help is on its way."),
    "hinglish": ("Abhi 112 call karein, chahe sab theek lag raha ho: kuch dawaiyan ghanton baad nuksaan karti hain. Batayein kya liya, kitna "
                 "aur kab, aur packet sambhaal kar rakhein. Ulti karwane ki koshish mat kijiye. Agar yeh jaan dene ke liye liya gaya tha, to "
                 "madad raaste mein ho tab Tele MANAS 14416 par baat karein: free hai, din-raat, aapke liye bhi aur saath wale ke liye bhi."),
}
STROKE_HELP = {
    "en": ("Those can be signs of a stroke, and minutes matter. Call 112 now, even if they pass. Note the time they began, because "
           "the doctors will ask. Don't give food, water or any medicine while you wait."),
    "hinglish": ("Yeh stroke ke signs ho sakte hain, aur ek-ek minute zaroori hai. Abhi 112 call karein, chahe yeh theek ho jaayein. Kab "
                 "shuru hua woh time yaad rakhein, doctor poochenge. Intezaar mein khaana, paani ya koi dawai mat dijiye."),
}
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
