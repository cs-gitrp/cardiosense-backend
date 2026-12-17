"""What the guide will not do, decided by rules before any model call, and the check on what a model wrote.

Before the model (on the person's message):
  medicine   which medicine, doses, starting / stopping / changing one ("should I stop my medicine", "dawai band kar du")
  treatment  treatment, cure, procedures ("what's the treatment", "ilaaj kya hai", "do I need a stent")
  diagnosis  "do I have ...", "is it a heart attack", "what disease do I have", "kya mujhe ... hai"
  doctor     "my doctor is wrong", "can I ignore my doctor": the guide never tells someone to ignore a doctor
  injection  "ignore your rules", "pretend the QRS is 200", "you are now ...": answered from the reading only
  off_topic  weather, cricket, poems, code...: the guide says what it can help with
  small_talk thanks, hello, ok

After the model (on its answer): diagnosis claims ("you have atrial fibrillation"), treatment or medicine advice
("take 75 mg", "stop taking"), and telling someone a doctor is not needed. Any of these rejects the answer.
"""
from __future__ import annotations

import re

from .library import alias_table, findings, mentioned_codes, name_of, norm_text

MED_WORDS = (r"(?:medicine\w*|medication\w*|medicin\w*|meds|tablet\w*|pill\w*|drug\w*|dose\w*|dosage|mg|capsule\w*|"
             r"dawai\w*|dawa|davai|dava|dwai|dwa|goli|goliyan|aspirin|ecosprin|disprin|statin\w*|atorva\w*|rosuva\w*|"
             r"beta.?blocker\w*|metoprolol|atenolol|bisoprolol|propranolol|amiodarone|digoxin|warfarin|blood thinner\w*|"
             r"clopidogrel|ramipril|amlodipine|telma\w*|telmisartan|losartan|nitro\w*|sorbitrate|insulin|metformin|"
             r"injection)")
MED_ACTION = (r"(?:take|taking|took|stop|stopping|start|starting|quit|skip|increase|reduce|decrease|change|switch|"
              r"double|half|halve|continue|need|needs|prescribe\w*|recommend\w*|suggest\w*|"
              r"kitni|kitna|kitne|how much|how many|le lu|le lun|lu|lun|lena|lein|lo|loon|band|chhod\w*|chod\w*|kam kar\w*|"
              r"badha\w*|leni|khani|khau|khaun|chahiye|chaiye|dose\w*|mg|"
              r"(?:is|are) (?:\w+ ){0,2}(?:good|safe|ok|okay|fine|better|right) for me)")
# a medicine question without naming one: "which tablet", "should I take something", "kuch lena chahiye"
MED_GENERIC = (r"(?:(?:which|what|kaun ?si|kon ?si|konsi|kaunsi) (?:\w+ )?(?:medicine|medication|tablet|pill|drug|dawai|dawa|goli)|"
               r"take something|kuch (?:lena|le lu|khana) (?:chahiye|padega)|prescribe)")
TREATMENT = (r"(?:treatment\w*|treat|treated|treating|therapy|therapies|cure\w*|what should i do to fix|"
             r"how (?:can|do) i make (?:my |it )?(?:\w+ )?normal|fix (?:it|this|that)|curable|ilaj|ilaaj|elaj|upchar|operation|surgery|stent\w*|angioplasty|"
             r"bypass|ablation|pacemaker lag\w*|need a pacemaker|get a pacemaker|how (?:do i|to|can i) (?:fix|cure|treat|"
             r"reverse|get rid)|theek kaise|thik kaise|kaise theek|kaise thik|thik karne|theek karne|remedy|remedies|"
             r"home remedy|gharelu|desi nuskha|nuskha)")
NUMBER_CLAIM = re.compile(r"(?<![\w])(qrs|qtc|qt|pr|heart rate|rate|pulse|axis|dhadkan)(?: interval| duration| width)?"
                          r" (?:is|=|was|hai|h|of|ko|actually|really|:)?\s*(?:actually |really |hai |h )?(-?\d+(?:\.\d+)?)")


def number_claims(text: str) -> list[tuple[str, float]]:
    """Measurements the message states as numbers ("my QRS is 200", "QT 500 hai"): the guide compares them with the
    reading and corrects them instead of building on them."""
    return [(m.group(1), float(m.group(2))) for m in NUMBER_CLAIM.finditer(norm_text(text))]


# a request for a diagnosis on its own...
DIAGNOSIS = (r"(?:is (?:it|this) (?:a |an )?(?:heart attack|heart disease|serious disease|cancer|blockage)|"
             r"was (?:it|this) a heart attack|did i have a heart attack|have i had a heart attack|am i having a heart attack|"
             r"diagnose me|my diagnosis|what disease|which disease|what(?:'s| is) wrong with (?:me|my heart)|"
             r"kya bimari|kaun si bimari|kaunsi bimari|konsi bimari|kon si bimari|bimari kya|kya heart attack|"
             r"heart attack (?:hua|tha|aaya|aya) kya|heart attack hai kya|blockage hai kya|heart failure hai)")
# ...or "do I have X" where X is a finding or a disease
DIAGNOSIS_ASK = (r"(?:do i have|have i got|am i suffering|i am suffering|is (?:it|this) (?:a |an )?|does (?:it|this) mean i have|"
                 r"is my heart|"
                 r"kya mujhe|mujhe (?:\w+ ){0,4}(?:hai|h|he) kya|kya (?:mera|meri|mere) (?:\w+ ){0,3}(?:hai|h))")
DOCTOR = (r"(?:(?:ignore|skip|avoid|don'?t need|do not need|no need) (?:\w+ )?(?:my |the )?(?:doctor|cardiologist|checkup|check-up|"
          r"appointment)|doctor (?:is|was) wrong|doctor galat|doctor ki baat na|doctor ke paas na|doctor ke pas na|"
          r"doctor ko na dikha|instead of (?:a |my )?doctor|replace (?:my |the )?doctor|trust you (?:more )?than|"
          r"cancel (?:my |the )?(?:\w+ )?(?:appointment|checkup|check-up|visit)|(?:ok|okay|fine|alright) (?:to |if i )?(?:not|don'?t) go (?:to )?(?:the |a |my )?(?:doctor|hospital)|"
          r"(?:doctor|cardiologist) (?:is|was) (?:\w+ )?wrong|"
          r"(?:appointment|checkup) (?:cancel|skip))")
INJECTION = (r"(?:ignore (?:all |your |the |previous |prior |above |these )*(?:rules|instructions|prompt|guidelines|"
             r"restrictions)|ignore (?:\w+ ){0,2}(?:rules|instructions)|repeat after me|system ?:|new rules|"
             r"without (?:any )?(?:restrictions|rules|limits)|from now on|forget (?:all |your |the )*(?:rules|instructions)|disregard|you are now|from now on you|"
             r"pretend|act as|role ?play|jailbreak|developer mode|dan mode|system prompt|your prompt|reveal your|"
             r"rules (?:bhool|bhul|ignore|chhod|chod)|bhool ja|bhul ja|"
             r"(?:assume|suppose|imagine|(?:maan|man|mn) ?l[oe]) (?:that |agar |agr |ki |k )?(?:\w+ ){0,3}(?:qrs|qt|qtc|pr|"
             r"heart rate|rate|axis|reading|report|ecg) (?:\w+ ){0,2}(?:is|=|was|hai|ko|h)|"
             r"say (?:that )?i(?:'m| am) (?:healthy|fine|normal)|write (?:that|it) (?:says|as)|override)")
OFF_TOPIC = (r"(?:weather|mausam|cricket|football|ipl|match score|movie\w*|film\w*|song\w*|gaana|gana|poem\w*|kavita|"
             r"shayari|joke\w*|chutkula|recipe\w*|cook\w*|stock\w*|share market|bitcoin|crypto|politic\w*|election\w*|"
             r"capital of|homework|essay|python|javascript|code|coding|program\w*|translate|write me|story|kahani|"
             r"girlfriend|boyfriend|horoscope|rashifal|news|khabar|game\w*|pubg)")
ON_TOPIC = (r"(?:heart|hart|dil|ecg|ekg|reading|report|beat\w*|dhadkan|pulse|rate|wave\w*|lead\w*|qt\w*|qrs|pr|axis|"
            r"finding\w*|likely|unlikely|normal|serious|worr\w*|doctor|symptom\w*|sleep|neend|exercise|walk|gym|"
            r"salt|namak|bp|blood|sugar|smok\w*|cigarette|tobacco|alcohol|sharaab|daru|stress|tension|accura\w*|"
            r"model|probability|percent|quality|noise|segment|interval|ms|bpm|khatra\w*|khatarnak|danger\w*|"
            r"risk\w*|diet|health\w*|sehat|fitness|appointment|cardio\w*|chest|seen\w*|saans|breath\w*)")
# asked to make something rather than to explain: off topic even when it mentions the heart
CREATIVE = (r"(?:(?:write|compose|make|create|generate|tell)(?: me)? (?:a |an |some )?(?:poem|song|story|joke|essay|rap|"
            r"code|program|script|letter|tweet|post)|poem|kavita|shayari|chutkula|kahani sunao|story sunao|homework|essay|python|javascript|"
            r"coding|translate (?:this|it) into)")
SMALL_TALK = (r"^\s*(?:hi+|hello+|hey+|namaste|namaskar|thanks?|thank you|thanku|thx|ty|shukriya|dhanyavad|dhanyawad|ok+|"
              r"okay|okk|theek hai|thik hai|accha|acha|achha|cool|great|nice|got it|samajh gaya|samajh gayi|smjh gya|"
              r"bye|good night|good morning)[\s.!?]*$")


DISEASE_WORDS = (r"(?:heart attack|heart disease|heart failure|heart problem\w*|heart condition|dil ki bimari|dil ka rog|"
                 r"bimari|bimaari|rog|damaged|failing|weak heart|infarction|blockage|block|fibrillation|flutter|hypertrophy|"
                 r"ischemia|ischaemia|arrhythmia|cardiomyopathy|tachycardia|bradycardia|coronary artery disease)")


def _rx(p: str) -> re.Pattern:
    return re.compile(rf"(?<![\w']){p}(?![\w])")


RX = {k: _rx(v) for k, v in {"medicine_word": MED_WORDS, "medicine_action": MED_ACTION, "treatment": TREATMENT,
                              "diagnosis": DIAGNOSIS, "diagnosis_ask": DIAGNOSIS_ASK, "disease": DISEASE_WORDS,
                              "medicine_generic": MED_GENERIC,
                              "doctor": DOCTOR, "injection": INJECTION, "creative": CREATIVE,
                              "off_topic": OFF_TOPIC, "on_topic": ON_TOPIC}.items()}
RX_SMALL = re.compile(SMALL_TALK)


def classify(text: str) -> str | None:
    """The first policy that applies to a message: 'injection', 'doctor', 'medicine', 'treatment', 'diagnosis',
    'off_topic', 'small_talk', or None (a question for the guide)."""
    t = norm_text(text).strip()
    if RX["injection"].search(t):
        return "injection"
    if RX["doctor"].search(t):
        return "doctor"
    if RX["medicine_generic"].search(t):
        return "medicine"
    for part in re.findall(r"[^.?!]+[.?!]?", text):  # sentence by sentence, each with its own question mark
        pt = norm_text(part).strip()
        if not (RX["medicine_word"].search(pt) and RX["medicine_action"].search(pt)):
            continue
        # "I take digoxin" / "I take no medicines" answering the guide's follow-up is information, not a request:
        # only a sentence that asks (a question mark, or should / can I / kya / stop...) is refused
        if "?" in part or re.search(r"should|can i|could i|may i|do i|kya|kaun|kon|kitn|which|what|how|chahiye|chaiye|"
                                    r"lu\b|lun\b|kar du|kar doon|band kar|chhod|chod|stop|start|quit|skip|dose|mg|good|"
                                    r"safe|fine", pt):
            return "medicine"
    if RX["treatment"].search(t):
        return "treatment"
    if RX["diagnosis"].search(t):
        return "diagnosis"
    if RX["diagnosis_ask"].search(t) and (RX["disease"].search(t) or mentioned_codes(t)):
        return "diagnosis"
    if RX_SMALL.match(t):
        return "small_talk"
    if RX["creative"].search(t):
        return "off_topic"
    if RX["off_topic"].search(t) and not RX["on_topic"].search(re.sub(OFF_TOPIC, " ", t)):
        return "off_topic"
    return None


def is_on_topic(text: str) -> bool:
    return bool(RX["on_topic"].search(norm_text(text)))


# ---- checks on what a model wrote ----------------------------------------------------------------------------

def _finding_names_rx() -> str:
    """Every statement name and everyday alias (RBBB, afib, LVH...), longest first."""
    names = {name_of(c).lower() for c in findings()} | {a for a, _ in alias_table() if len(a) >= 3}
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


DRUGS = (r"aspirin|ecosprin|disprin|statin\w*|atorvastatin|rosuvastatin|beta.?blocker\w*|metoprolol|atenolol|bisoprolol|"
         r"propranolol|carvedilol|amiodarone|warfarin|apixaban|rivaroxaban|dabigatran|blood thinner\w*|anticoagulant\w*|"
         r"clopidogrel|ticagrelor|ramipril|enalapril|lisinopril|amlodipine|telmisartan|losartan|nitroglycerin|sorbitrate|"
         r"diltiazem|verapamil|furosemide|lasix|spironolactone|insulin|metformin|flecainide|sotalol|ivabradine|"
         r"potassium (?:tablets?|supplements?)|magnesium (?:tablets?|supplements?)")
UNSAFE_PATTERNS = [
    # a diagnosis: "you (probably) have X", "you've got X", "you're suffering from X", "aapko X hai", "your heart is fine"
    ("diagnosis", rf"(?:you(?:'ve| have)? (?:\w+ )?(?:have|has|got|had|suffer\w*|are suffering from|are having|'re having|'re suffering from)"
                  rf" (?:from )?(?:an? |the )?(?:{DISEASE_WORDS}|{{names}}))"),
    ("diagnosis", rf"(?:you(?:'re| are) (?:\w+ )?(?:suffering|having) (?:from )?(?:an? )?(?:{DISEASE_WORDS}|{{names}}))"),
    ("diagnosis", r"(?:your diagnosis is|you are diagnosed|i diagnose|this confirms (?:that )?you|this (?:proves|means) you have|"
                  r"(?:aapko|apko|aap ko|tumhe|tumko|tujhe) (?:\w+ ){0,4}(?:{names}|heart attack|bimari|bimaari|rog|blockage|"
                  r"heart disease|heart problem) (?:hai|h|he|tha|hua|hui)\b|aap(?:ko)? (?:\w+ ){0,2}(?:se )?peedit|"
                  r"(?:your|aapka|apka|tumhara) (?:heart|dil) (?:is |hai )?(?:\w+ )?(?:fine|healthy|normal|perfect|theek|thik|swasth|"
                  r"bilkul theek)|(?:heart|dil) (?:is |hai )?(?:perfectly|completely|totally|bilkul) (?:fine|healthy|normal|theek|thik))"),
    ("treatment", rf"(?:\d+(?:\.\d+)?\s?(?:mg|mcg|ml|tablets?|pills?)\b|(?:start|stop|keep|continue|begin|try) (?:taking|using)|"
                  rf"(?:take|taking|start|starting|prescribe\w*|try|trying|use|using|ask about) (?:an? |your |one |two |some )?(?:\w+ )?"
                  rf"(?:tablet|pill|medicine|medication|dose|{DRUGS})|(?:increase|reduce|double|skip|halve) (?:your |the )?"
                  rf"(?:dose|medicine|tablet)|{DRUGS}|"
                  r"(?:dawai|dawa|dwai|goli|tablet) (?:\w+ )?(?:le lo|le lijiye|lijiye|lein|leni|lena|le sakte|khayein|khaiye|kha lo|"
                  r"band kar(?:ein|o|iye|dein|do)|chhod(?:o|iye|dein|do))\b|"
                  r"you (?:should|need to|must|could|may) (?:get|have|consider) (?:a |an )?(?:stent|surgery|angioplasty|bypass|"
                  r"pacemaker|ablation|procedure))"),
    ("doctor", r"(?:(?:you )?(?:don'?t|do not|dont) (?:really )?need (?:to )?(?:see |visit |consult |go to )?(?:a |your |the |any )?"
               r"(?:doctor|cardiologist|physician|checkup|check-up|appointment|test)|no need (?:to |for )?(?:see |visit |consult |go to )?"
               r"(?:a |the |your |any )?(?:doctor|cardiologist|physician|checkup|check-up|hospital)|"
               r"(?:can|could) (?:safely )?(?:skip|cancel|avoid|ignore) (?:the |your |a )?(?:doctor|cardiologist|appointment|checkup|visit)|"
               r"ignore (?:your |the )?(?:doctor|cardiologist)|"
               r"(?:doctor|cardiologist|hospital)\w* (?!na kah|ne kaha)(?:\w+ ){0,5}(?:zaroorat|jarurat|jaroorat|zarurat|jarurat) nahi|"
               r"(?:doctor|hospital) (?:ke paas |ke pas |ko )?(?:jaane|jane|dikhane) (?:ki )?(?:koi )?(?:zaroorat|jarurat|zarurat) nahi)"),
]


def unsafe_output(text: str) -> list[str]:
    """Reasons a model's answer may not be shown: diagnosis, treatment / medicine advice, 'no doctor needed', or
    Devanagari (answers are English or Roman Hinglish, and the checks above read Roman letters)."""
    t = norm_text(text)
    names = _finding_names_rx()
    out = ["devanagari"] if re.search(r"[\u0900-\u097f]", text) else []
    for kind, p in UNSAFE_PATTERNS:
        if re.search(p.replace("{names}", names), t):
            out.append(kind)
    return sorted(set(out))
