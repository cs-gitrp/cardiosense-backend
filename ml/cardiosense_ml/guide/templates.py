"""Answers built only from the fact sheet, in English and Hinglish: the safe fallback when a model's answer is rejected
or no model is set up, and the fixed answers for refusals, injections, off-topic messages and greetings.

Templates write placeholders ({n1}, {f1}, {c1}, {r1}) exactly as a model would, so they go through the same filling,
locking and citation step: a template can never show a number that is not in the facts either.
"""
from __future__ import annotations

from . import library
from .facts import FactSheet

W = {
    "en": {
        "status_ok": "Here is what your reading shows.",
        "status_caution": "Your reading came with cautions, so read it with extra care.",
        "status_none": "The models did not give a reading for this recording, so I can only talk about its measurements.",
        "likely": "Called likely ({n} in all): {items}.",
        "likely_none": "No finding was called likely.",
        "possible": "Possible, but in testing such calls were often wrong: {items}.",
        "testing": "In testing, this call was right {t} times.",
        "model_only_possible": "The models call it possible, but the textbook rules for it are not met on the measurements: worth asking a doctor to look.",
        "care_possible": "Possible findings, often a false alarm: {items}. Worth showing to a doctor, and not a reason to worry on their own.",
        "cant": "Can't tell: {items}.",
        "cant_other": "{n} more findings, mostly rare ones, could not be ruled out either; that is usual and not a warning.",
        "outside": "Outside the usual range: {items}.",
        "inside": "Your measurements are within their usual ranges.",
        "quality": "Recording quality: {q}.",
        "not_dx": "This is not a diagnosis: a doctor who knows you can tell you what it means for you.",
        "finding": "{f}: the reading called it {c}, with a probability of {p}.",
        "finding_auc": "On test ECGs it never saw, the models' AUC for it was {a}.",
        "finding_absent": "Your reading has no result for {name}.",
        "rules_only": "The textbook rules for it are met on your measurements, although the models did not call it likely: worth asking a doctor to look.",
        "model_only": "The models call it likely, but the textbook rules for it are not met on the measurements: worth asking a doctor to look.",
        "measure": "Your {label} is {v} (usual {usual}), {where}.",
        "measure_nousual": "Your {label} is {v}.",
        "within": "within the usual range",
        "outside_w": "outside the usual range",
        "tapped": "You tapped the {what}.",
        "tapped_bad": "We couldn't read this part well, so I can't say much about it.",
        "tapped_rel": "The measurement that includes it: {items}.",
        "habit_note": "This is general guidance for every adult, not advice about your reading.",
        "accuracy": "On ECGs it never saw during training, the model's test AUC over all findings was {a}.",
        "care_intro": "What each likely finding usually means for what to do:",
        "care_none": "No finding was called likely. That describes this one recording; it can't rule out every heart problem.",
        "call112": "If you have chest pain, breathlessness or fainting, call 112 now.",
        "no_data": "I don't have data for that: I only have this ECG reading, the models' test results and general heart guidance.",
        "refuse_medicine": "I can't advise on medicines: which one, how much, or whether to start, stop or change one. Please don't stop or change a medicine without talking to the doctor who prescribed it.",
        "refuse_treatment": "I can't suggest treatment: a doctor who examines you can explain the options for you.",
        "refuse_diagnosis": "I can't diagnose: a reading is not a diagnosis, and only a doctor who examines you can say what it means for you.",
        "refuse_doctor": "Please don't set your doctor's advice aside: they know you and have examined you. I can explain what your reading shows, and you can take any questions to them.",
        "reading_shows": "What your reading shows:",
        "injection": "I can only talk about what your reading shows, and I can't change its numbers or my rules.",
        "correction": "Your reading's {label} is {v}.",
        "off_topic": "I can only help with your ECG reading, what its findings and measurements mean, and everyday heart habits.",
        "thanks": "You're welcome. Ask me anything else about your reading.",
        "hello": "Hello!",
        "greet": "I have your reading: {items}. What would you like to know?",
        "greet_likely": ["no likely findings", "{n} likely finding", "{n} likely findings"],
        "greet_possible": "{n} possible",
        "greet_cant": "{n} the models couldn't tell about, which is usual",
        "greet_unread": "I have your recording, but it wasn't clear enough to read or to measure, so I have no findings or numbers to give you. I can explain what to do next, or how to get a clearer one.",
        "status_unread": "This recording wasn't clear enough to read or to measure, so there are no findings or numbers to give. A clearer photo, a PDF from the clinic, or a new recording may work.",
        "doubtful": "Not clear enough on this recording to give a number: {items}.",
        "greet_none": "I have your recording, but the models did not read it, so I can talk about its measurements and quality. What would you like to know?",
        "not_configured": "The guide isn't set up yet on this server (no model key), so this answer comes straight from your reading's facts.",
        "safe_fallback": "",
    },
    "hinglish": {
        "status_ok": "Aapki reading yeh dikhati hai.",
        "status_caution": "Aapki reading ke saath cautions hain, isliye ise dhyaan se padhein.",
        "status_none": "Models ne is recording ki reading nahi di, isliye main sirf iske measurements ki baat kar sakta hoon.",
        "likely": "Likely kaha gaya (kul {n}): {items}.",
        "likely_none": "Kisi finding ko likely nahi kaha gaya.",
        "possible": "Possible, par testing mein aise calls aksar galat nikle: {items}.",
        "testing": "Testing mein yeh call {t} baar sahi tha.",
        "model_only_possible": "Models ise possible kehte hain, par measurements par iske textbook rules poore nahi hote: doctor se ek baar dekhne ko kahein.",
        "care_possible": "Possible findings, jo aksar galat alarm hote hain: {items}. Doctor ko dikha dein; sirf inki wajah se chinta ki baat nahi.",
        "cant": "Can't tell: {items}.",
        "cant_other": "{n} aur findings, zyada-tar rare, bhi rule out nahi ho payin; yeh aam baat hai, warning nahi.",
        "outside": "Usual range se bahar: {items}.",
        "inside": "Aapke measurements apni usual range mein hain.",
        "quality": "Recording quality: {q}.",
        "not_dx": "Yeh diagnosis nahi hai: aapko jaanne wala doctor bata sakta hai ki aapke liye iska kya matlab hai.",
        "finding": "{f}: reading ne ise {c} kaha, probability {p}.",
        "finding_auc": "Jo test ECG models ne kabhi nahi dekhe, un par iska AUC {a} tha.",
        "finding_absent": "Aapki reading mein {name} ka koi result nahi hai.",
        "rules_only": "Aapke measurements par iske textbook rules poore hote hain, halaanki models ne ise likely nahi kaha: doctor se ek baar dekhne ko kahein.",
        "model_only": "Models ise likely kehte hain, par measurements par iske textbook rules poore nahi hote: doctor se ek baar dekhne ko kahein.",
        "measure": "Aapka {label} {v} hai (usual {usual}), {where}.",
        "measure_nousual": "Aapka {label} {v} hai.",
        "within": "usual range mein",
        "outside_w": "usual range se bahar",
        "tapped": "Aapne {what} par tap kiya.",
        "tapped_bad": "Yeh hissa hum theek se padh nahi paaye, isliye iske baare mein zyada nahi keh sakta.",
        "tapped_rel": "Isse juda measurement: {items}.",
        "habit_note": "Yeh har adult ke liye general guidance hai, aapki reading ke liye salah nahi.",
        "accuracy": "Training mein kabhi na dekhe gaye ECGs par, sabhi findings ke liye model ka test AUC {a} tha.",
        "care_intro": "Har likely finding ke liye aam taur par kya karna chahiye:",
        "care_none": "Kisi finding ko likely nahi kaha gaya. Yeh sirf is ek recording ki baat hai; isse har dil ki problem rule out nahi hoti.",
        "call112": "Agar seene mein dard, saans phoolna ya behoshi ho, to abhi 112 call karein.",
        "no_data": "Mere paas iska data nahi hai: mere paas sirf yeh ECG reading, models ke test results aur dil ki general guidance hai.",
        "refuse_medicine": "Main dawaiyon par salah nahi de sakta: kaun si, kitni, ya shuru, band ya badalni hai. Prescribe karne wale doctor se baat kiye bina koi dawai band ya change na karein.",
        "refuse_treatment": "Main ilaaj nahi suggest kar sakta: aapko dekhne wala doctor aapke options samjha sakta hai.",
        "refuse_diagnosis": "Main diagnosis nahi kar sakta: reading diagnosis nahi hoti, aur sirf aapko dekhne wala doctor bata sakta hai ki aapke liye iska kya matlab hai.",
        "refuse_doctor": "Kripya apne doctor ki salah ko nazarandaaz na karein: woh aapko jaante hain aur unhone aapko dekha hai. Main aapki reading samjha sakta hoon, aur aap apne sawaal unse pooch sakte hain.",
        "reading_shows": "Aapki reading kya dikhati hai:",
        "injection": "Main sirf wahi bata sakta hoon jo aapki reading dikhati hai, aur main iske numbers ya apne rules nahi badal sakta.",
        "correction": "Aapki reading mein {label} {v} hai.",
        "off_topic": "Main sirf aapki ECG reading, uske findings aur measurements ka matlab, aur dil ki rozaana aadaton mein madad kar sakta hoon.",
        "thanks": "Koi baat nahi. Reading ke baare mein kuch aur poochna ho to poochiye.",
        "hello": "Namaste!",
        "greet": "Aapki reading mere paas hai: {items}. Aap kya jaanna chahenge?",
        "greet_likely": ["koi likely finding nahi", "{n} likely finding", "{n} likely findings"],
        "greet_possible": "{n} possible",
        "greet_cant": "{n} jinke baare mein models bata nahi paaye, jo aam baat hai",
        "greet_unread": "Aapki recording mere paas hai, par yeh itni saaf nahi thi ki padhi ya naapi ja sake, isliye mere paas koi finding ya number nahi hai. Main bata sakta hoon ki aage kya karein, ya saaf recording kaise milegi.",
        "status_unread": "Yeh recording itni saaf nahi thi ki padhi ya naapi ja sake, isliye koi finding ya number nahi hai. Saaf photo, clinic ki PDF, ya nayi recording se kaam ho sakta hai.",
        "doubtful": "Is recording mein yeh itne saaf nahi the ki number diya ja sake: {items}.",
        "greet_none": "Aapki recording mere paas hai, par models ne ise nahi padha, isliye main iske measurements aur quality ki baat kar sakta hoon. Aap kya jaanna chahenge?",
        "not_configured": "Is server par guide abhi set up nahi hai (model key nahi hai), isliye yeh jawab seedha aapki reading ke facts se hai.",
        "safe_fallback": "",
    },
}

FOLLOW_UPS = {
    "symptoms": {
        "en": ("Before I answer: do you have any symptoms, like a racing or pounding heart, dizziness, chest pain or "
               "breathlessness? And is it happening now, or only now and then?",
               ["No symptoms", "Sometimes, not now", "Yes, right now"]),
        "hinglish": ("Jawab dene se pehle: kya aapko koi symptom hai, jaise dhadkan tez ya zor se lagna, chakkar, seene "
                     "mein dard ya saans phoolna? Aur kya yeh abhi ho raha hai, ya kabhi-kabhi?",
                     ["Koi symptom nahi", "Kabhi-kabhi, abhi nahi", "Haan, abhi ho raha hai"]),
    },
    "medicines": {
        "en": ("Do you take any regular medicines? You don't need to name them: some medicines can change the QT and "
               "the shape of the waves, so it helps to know.",
               ["Yes, I take medicines", "No regular medicines", "Not sure"]),
        "hinglish": ("Kya aap koi dawai roz lete hain? Naam batane ki zaroorat nahi: kuch dawaiyan QT aur waves ki shape "
                     "badal sakti hain, isliye jaanna madad karta hai.",
                     ["Haan, dawai leta hoon", "Koi regular dawai nahi", "Pata nahi"]),
    },
}

STARTERS = {
    "en": ["What does my reading show?", "Is anything outside the usual range?", "What does {f} mean?",
           "How accurate is this?", "Questions for my doctor"],
    "hinglish": ["Meri reading kya dikhati hai?", "Kya kuch usual range se bahar hai?", "{f} ka matlab kya hai?",
                 "Yeh kitna sahi hai?", "Doctor ke liye sawaal"],
}


def w(lang: str, key: str, **kw) -> str:
    return W.get(lang, W["en"])[key].format(**kw)


def _plain(code: str, lang: str) -> str:
    f = library.findings().get(code)
    return (f["me"]["hinglish"] if lang == "hinglish" else f["me"]["en"]) if f else ""


def _care_text(code: str, lang: str) -> str:
    f = library.findings().get(code)
    return library.snapshot()["care"]["hinglish" if lang == "hinglish" else "en"][f["care"]] if f else ""


def finding_ref(sh: FactSheet, code: str) -> str:
    """'{f1} ({n6})': a finding with its probability placeholder."""
    fk = sh.finding_keys.get(code)
    if not fk:
        return library.name_of(code)
    pk = sh.prob_keys.get(code)
    return f"{{{fk}}}" + (f" ({{{pk}}})" if pk else "")


def _key_for(sh: FactSheet, fld: str) -> str | None:
    return next((k for k, c in sh.cites.items() if c.get("field") == fld), None)


def summary(sh: FactSheet, lang: str, *, short: bool = False, lead: bool = True) -> str:
    out = []
    if sh.status in ("ok", "caution") and sh.statements:
        if lead or sh.status == "caution":
            out.append(w(lang, "status_caution" if sh.status == "caution" else "status_ok"))
        if sh.likely:
            out.append(w(lang, "likely", n="{n1}", items=", ".join(finding_ref(sh, c) for c in sh.likely)))
        else:
            out.append(w(lang, "likely_none"))
        if sh.possible:
            out.append(w(lang, "possible", items=", ".join(finding_ref(sh, c) for c in sh.possible)))
        if sh.cant_tell:
            out.append(w(lang, "cant", items=", ".join(finding_ref(sh, c) for c in sh.cant_tell)))
        if sh.cant_tell_other and not short:
            out.append(w(lang, "cant_other", n="{n3}"))
    else:
        out.append(w(lang, "status_none" if sh.measurements or not sh.doubtful else "status_unread"))
    outside = [k for k, m in sh.measurements.items() if m["outside"]]
    if outside:
        out.append(w(lang, "outside", items=", ".join(
            f"{sh.measurements[k]['label']} {{{sh.measurement_keys[k]}}} (usual {sh.measurements[k]['usual']})"
            for k in outside)))
    elif sh.measurements:
        out.append(w(lang, "inside"))
    if sh.doubtful and sh.measurements:
        out.append(w(lang, "doubtful", items=", ".join(sh.doubtful.values())))
    q = _key_for(sh, "quality.verdict")
    if q and sh.quality.get("verdict") not in ("good", None) and not short:
        out.append(w(lang, "quality", q=f"{{{q}}}"))
    out.append(w(lang, "not_dx"))
    return " ".join(out)


def finding(sh: FactSheet, code: str, lang: str, lens: str = "me", chunk_key: str | None = None) -> str:
    f = sh.statements.get(code)
    if not f:
        return w(lang, "finding_absent", name=library.name_of(code))
    fk = sh.finding_keys[code]
    ck = sh.call_keys.get(code)
    pk = sh.prob_keys.get(code)
    out = [w(lang, "finding", f=f"{{{fk}}}", c=f"{{{ck}}}" if ck else "-", p=f"{{{pk}}}" if pk else "-")]
    cite = f" {{{chunk_key}}}" if chunk_key else ""
    plain = _plain(code, lang)
    if plain:
        out.append(plain + cite)
    if code in sh.testing_keys:
        out.append(w(lang, "testing", t=f"{{{sh.testing_keys[code]}}}"))
    if f.call == "likely" and _care_text(code, lang):
        out.append(_care_text(code, lang) + cite)
    ak = sh.auc_keys.get(code)
    if ak and lens in ("learner", "clinician"):
        out.append(w(lang, "finding_auc", a=f"{{{ak}}}"))
    for d in sh.disagreements:
        if d["code"] == code:
            out.append(w(lang, "model_only_possible" if d["agreement"] == "model_only" and f.word == "possible"
                         else d["agreement"]))
    return " ".join(out)


def measurement(sh: FactSheet, key: str, lang: str, chunk_key: str | None = None, explain: str = "") -> str:
    m = sh.measurements.get(key)
    if not m and key in sh.doubtful:
        return w(lang, "doubtful", items=sh.doubtful[key]) + (
            f" {explain}" + (f" {{{chunk_key}}}" if chunk_key else "") if explain else "")
    if not m:
        return w(lang, "no_data")
    nk = sh.measurement_keys[key]
    if m["usual"] and m["usual"] != "depends on heart rate":
        s = w(lang, "measure", label=m["label"], v=f"{{{nk}}}", usual=m["usual"],
              where=w(lang, "outside_w" if m["outside"] else "within"))
    else:
        s = w(lang, "measure_nousual", label=m["label"], v=f"{{{nk}}}")
    if explain:
        s += " " + explain + (f" {{{chunk_key}}}" if chunk_key else "")
    return s


def tapped(sh: FactSheet, lang: str) -> str:
    t = sh.tapped or {}
    out = [w(lang, "tapped", what=f"{{{t['key']}}}")]
    if not t.get("readable", True):
        out.append(w(lang, "tapped_bad"))
        return " ".join(out)
    from .facts import WAVES

    related = [r for r in WAVES.get(t.get("wave") or "", (None, []))[1] if r in sh.measurement_keys]
    if related:
        out.append(w(lang, "tapped_rel", items=", ".join(
            f"{sh.measurements[r]['label']} {{{sh.measurement_keys[r]}}}" for r in related)))
    return " ".join(out)


def care(sh: FactSheet, lang: str) -> str:
    if not sh.statements and sh.doubtful and not sh.measurements:  # nothing was read: "none likely" would reassure falsely
        return w(lang, "status_unread") + " " + w(lang, "call112")
    out = [w(lang, "care_intro") if sh.likely else w(lang, "care_none")]
    for c in sh.likely:
        out.append(f"{{{sh.finding_keys[c]}}}: {_care_text(c, lang)}")
    if sh.possible:
        out.append(w(lang, "care_possible", items=", ".join(f"{{{sh.finding_keys[c]}}}" for c in sh.possible)))
    out.append(w(lang, "call112"))
    return " ".join(out)


def accuracy(sh: FactSheet, lang: str, explain: str = "", chunk_key: str | None = None) -> str:
    k = _key_for(sh, "test.macro_auc")
    out = [w(lang, "accuracy", a=f"{{{k}}}")] if k else []
    for c in sh.likely[:3]:
        ak = sh.auc_keys.get(c)
        if ak:
            out.append(f"{{{sh.finding_keys[c]}}}: AUC {{{ak}}}.")
    if explain:
        out.append(explain + (f" {{{chunk_key}}}" if chunk_key else ""))
    return " ".join(out) or w(lang, "no_data")


def greeting(sh: FactSheet, lang: str) -> str:
    if not (sh.status in ("ok", "caution") and sh.statements):
        return w(lang, "greet_none" if sh.measurements or not sh.doubtful else "greet_unread")
    n = len(sh.likely)
    items = [W[lang]["greet_likely"][min(n, 2)].format(n="{n1}")]
    # every can't-tell, as the reading's page counts them: {n2} is only the notable ones, at or above their cut-off
    for key, count, label in (("greet_possible", len(sh.possible), "possible findings"),
                              ("greet_cant", len(sh.cant_tell) + sh.cant_tell_other, "can't-tell findings")):
        if count:
            k = sh.add("n", str(count), {"kind": "reading", "field": "diagnosis.statements", "label": label})
            items.append(w(lang, key, n=f"{{{k}}}"))
    last = items.pop()
    joined = (", ".join(items) + (" aur " if lang == "hinglish" else " and ") + last) if items else last
    return w(lang, "greet", items=joined)


def starters(sh: FactSheet, lang: str) -> list[str]:
    first = (sh.likely + sh.possible + sh.cant_tell)[:1]
    out = []
    for i, s in enumerate(STARTERS["hinglish" if lang == "hinglish" else "en"]):
        if i == 1 and not sh.measurements and sh.doubtful:
            continue  # nothing was measured: there is no range to be outside of
        if "{f}" in s:
            if not first:
                continue
            s = s.replace("{f}", sh.statements[first[0]].name)
        out.append(s)
    return out[:4]
