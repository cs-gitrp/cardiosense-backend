"""Before your appointment: 3 to 5 questions to take to the doctor, built from the reading (likely findings worth
mentioning, the notable can't-tells, textbook rules that disagree with the models, measurements outside their usual
range, and recording quality). Templates only, no model: a question never states a diagnosis or a treatment
(checked by the same safety rules the guide's answers pass), and every number in it comes from the reading.
"""
from __future__ import annotations

from . import facts as factsheet
from .pipeline import render
from .policy import unsafe_output
from .locked import unknown_numbers

Q = {
    "en": {
        "likely": "The reading called {f} likely ({p}). What does it mean for me, and is any further test needed?",
        "possible": "The reading called {f} possible, which in testing was often a false alarm. Could you check it on the ECG?",
        "model_only_possible": "The models called {f} possible, but the textbook rules for it weren't met. Could you look at this on the ECG?",
        "cant": "The reading couldn't tell about {f}. Would another test help to check it?",
        "rules_only": "The textbook rules for {f} were met on my measurements, but the models didn't call it likely. Could you look at this on the ECG?",
        "model_only": "The models called {f} likely, but the textbook rules for it weren't met. Could you look at this on the ECG?",
        "measure": "My {label} was {v} (usual {usual}). Is that something to watch?",
        "quality": "The recording quality was {q}. Should the ECG be repeated?",
        "general": "Is there anything on this ECG you would like to check again at a later visit?",
        "symptoms": "Which symptoms should make me seek help straight away?",
        "checks": "Which regular checks, like blood pressure or blood sugar, should I keep up?",
        "cant_calm": "The reading couldn't tell about {f}. Is that worth checking, or is it usual?",
    },
    "hinglish": {
        "likely": "Reading ne {f} ko likely kaha ({p}). Mere liye iska kya matlab hai, aur kya koi aur test chahiye?",
        "possible": "Reading ne {f} ko possible kaha, jo testing mein aksar galat alarm nikla. Kya aap ise ECG par check kar sakte hain?",
        "model_only_possible": "Models ne {f} ko possible kaha, par iske textbook rules poore nahi hue. Kya aap ECG par ise dekh sakte hain?",
        "cant": "Reading {f} ke baare mein can't tell thi. Kya koi aur test isse check karne mein madad karega?",
        "rules_only": "Mere measurements par {f} ke textbook rules poore hue, par models ne ise likely nahi kaha. Kya aap ECG par ise dekh sakte hain?",
        "model_only": "Models ne {f} ko likely kaha, par iske textbook rules poore nahi hue. Kya aap ECG par ise dekh sakte hain?",
        "measure": "Mera {label} {v} tha (usual {usual}). Kya ispar nazar rakhni chahiye?",
        "quality": "Recording quality {q} thi. Kya ECG dobara karwana chahiye?",
        "general": "Kya is ECG mein kuch hai jo aap agli visit par dobara check karna chahenge?",
        "symptoms": "Kaun se symptoms hon to mujhe turant help leni chahiye?",
        "checks": "Blood pressure ya blood sugar jaise kaun se regular checks mujhe karwate rehna chahiye?",
        "cant_calm": "Reading {f} ke baare mein can't tell thi. Kya yeh check karne layak hai, ya yeh aam hai?",
    },
}
CARE_RANK = {"urgent": 0, "soon": 1, "mention": 2, "calm": 3, None: 4}


def questions(reading: dict, language: str = "en", lens: str = "me") -> dict:
    lang = language if language in ("en", "hinglish") else "en"
    sh = factsheet.build(reading, lens=lens, language=lang)
    t = Q[lang]
    raw: list[tuple[str, str]] = []  # (based_on, text with placeholders)

    def fref(code: str) -> str:
        return f"{{{sh.finding_keys[code]}}}"

    def pref(code: str) -> str:
        k = sh.prob_keys.get(code)
        return f"{{{k}}}" if k else ""

    likely = sorted((c for c in sh.likely if sh.statements[c].care != "calm"), key=lambda c: CARE_RANK[sh.statements[c].care])
    for c in likely[:2]:
        raw.append((f"likely:{c}", t["likely"].format(f=fref(c), p=pref(c))))
    for d in sh.disagreements[:1]:
        soft = d["agreement"] == "model_only" and sh.statements[d["code"]].word == "possible"
        raw.append((f"{d['agreement']}:{d['code']}", t["model_only_possible" if soft else d["agreement"]].format(f=fref(d["code"]))))
    asked = {b.split(":", 1)[-1] for b, _ in raw}
    possible = sorted((c for c in sh.possible if sh.statements[c].care != "calm" and c not in asked),
                      key=lambda c: CARE_RANK[sh.statements[c].care])
    for c in possible[:1]:
        raw.append((f"possible:{c}", t["possible"].format(f=fref(c))))
    cant = sorted(sh.cant_tell, key=lambda c: (CARE_RANK[sh.statements[c].care], -(sh.statements[c].probability or 0)))
    for c in [c for c in cant if sh.statements[c].care != "calm"][:1]:
        raw.append((f"cant_tell:{c}", t["cant"].format(f=fref(c))))
    for k, m in sh.measurements.items():
        if m["outside"] and len(raw) < 4:
            raw.append((f"measurement:{k}", t["measure"].format(label=m["label"], v=f"{{{sh.measurement_keys[k]}}}",
                                                               usual=m["usual"])))
    qk = next((k for k, c in sh.cites.items() if c.get("field") == "quality.verdict"), None)
    if qk and sh.quality.get("verdict") not in ("good", None) and len(raw) < 5:
        raw.append(("quality", t["quality"].format(q=f"{{{qk}}}")))
    calm_cant = [c for c in cant if sh.statements[c].care == "calm"]
    if len(raw) < 3 and calm_cant:
        raw.append((f"cant_tell:{calm_cant[0]}", t["cant_calm"].format(f=fref(calm_cant[0]))))
    for extra in ("symptoms", "checks", "general"):
        if len(raw) < 3:
            raw.append((extra, t[extra]))
    out = []
    for based_on, text in raw[:5]:
        plain, marked, unknown, cites = render(text, sh)
        # the same checks as the guide's answers: no unknown slot, no number outside the reading, no diagnosis or
        # treatment wording. A template that failed them would be a bug: leave the question out rather than show it
        if unknown or unknown_numbers(plain, sh.numbers) or unsafe_output(plain):
            continue
        out.append({"text": marked, "plain": plain, "based_on": based_on, "citations": cites})
    return {"language": lang, "questions": out,
            "note": {"en": "Questions to ask, not answers: only your doctor can tell what applies to you.",
                     "hinglish": "Yeh poochne ke sawaal hain, jawab nahi: sirf aapka doctor bata sakta hai ki aap par kya laagu hota hai."}[lang]}
