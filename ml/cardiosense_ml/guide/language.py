"""Which language a message is in: English, Hinglish (Hindi in Roman letters, as people type it, including shortened
spellings like "mnle agr kch wrds omt") or Devanagari Hindi. The guide answers Devanagari in Hinglish.

Rules, not a model: a list of common Roman-Hindi words and their loose spellings against a list of common English
function words. Words that are common in both ("me", "to", "do", "main", "hi") count for neither.
"""
from __future__ import annotations

import re

HINDI = set("""
hai h hy he hain hn hai? kya kia kyaa ky kyu kyun kyon kiun q mera meri mere mra mri mre mujhe muje mjhe mujhko mko
mujh hum hm hamara humara aap ap aapka apka aapki apki aapke apke tum tm tera teri tumhara tumhari nahi nhi nai ni
nahin nehi naa ka ki ke ko se mein mei mai aur ar bhi bhee yeh ye yah woh wo vo voh kaise kese kaisa kesa kaisi kitna
kitni kitne ktna kab kaha kahan kha kuch kch kuchh kuchch agar agr toh tou hoga hogi hoge hota hoti ho hu hoon hun
raha rha rahi rhi rahe rhe gaya gya gayi gyi gye matlab mtlb mtlab samjha smjha samjhao smjhao samjhaiye samjhayein
samajh smjh batao btao bataiye btaiye batayein bata bta chahiye chaiye chahie sakta skta sakti skti sakte skte karna
krna karu kru karo kro kar kr dil dard drd theek thik thk accha acha achha sahi shi galat zyada jyada jada kam bahut
bht bohot bhot khatra khatarnak khatarnaak darr dar tha thi wala wali wale liye lie abhi abi pehle pahle baad bad ab
sab sirf koi kaun kon iska iski iske uska uski isme ismein usme padh padho dekh dekho mnle maan mann lo lijiye dijiye
chalega chal kyunki kyuki kyoki lekin par magar phir fir aise waise ek do teen yaar bhai dost samasya dikkat dikkat
pareshani taklif takleef bimari bimaari dawai dawa goli doctor-ko jaana jana karwana neend sona khana namak dhadkan
seena seene sine chhati chati saans sans behosh chakkar ghabrahat thakan kamzori jab tab ya haan han hn ji jee bilkul
na apna apni apne dikhao dikhaiye dikhayein sunao suniye chalegi chalegi chalega thodi thoda thode bharosa karun karoon lu loon lun du doon chhod chhodu chodu band sharaab daaru shukriya dhanyavaad dhanyawad namaste namaskar aaj kal mausam gaana kahani rashifal fayda nuksaan asar padta padti hoti hota hogi sakta saktey maine humne unhone lagta lagti lag raha rahe wali wala khatam shuru matlb mtlb hua hui hue ilaaj ilaj nuskha gharelu goli dawai kaunsi konsi kaun kon roz rozana zaroor jaroor chahiye chahie maana jaata jaati aaya aayi gaya gayi kyaa kahan jaun jau
""".split())
ENGLISH = set("""
the a an is are was were am be been being what which who whom whose why how when where this that these those my your
our their his her its it i you we they he she of in on at for with from by about into than then there here and or but
not no yes can could should would will shall may might must do does did have has had get got mean means meaning
explain tell show please if so because just also very much many any some all every each normal heart reading ecg
""".split())
AMBIGUOUS = {"me", "to", "do", "main", "hi", "he", "par", "bad", "ab", "jab", "ji", "q", "h", "a", "ar", "hn", "han",
             "bhi", "bat", "dar", "kar", "sab", "doctor", "the", "is", "to"}
HINDI -= AMBIGUOUS
ENGLISH -= AMBIGUOUS
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def detect(text: str) -> str:
    """'devanagari', 'hinglish', 'en', or 'unknown' when there is too little to tell (e.g. "QT?" or "ok")."""
    if len(DEVANAGARI.findall(text)) >= 2:
        return "devanagari"
    words = re.findall(r"[a-z']+", text.lower())
    hi = sum(w in HINDI for w in words)
    en = sum(w in ENGLISH for w in words)
    if hi == 0 and en == 0:
        return "unknown"
    if hi >= 2 and hi >= en * 0.5:
        return "hinglish"
    if hi >= 1 and en == 0:
        return "hinglish"
    if hi > en:
        return "hinglish"
    return "en"


def reply_language(messages: list[dict], requested: str = "auto") -> tuple[str, str]:
    """(detected language of the last user message, the language to answer in: 'en' or 'hinglish').

    The last message decides when it is clear; otherwise earlier user messages, then the site's language switch
    (`requested`: 'en', 'hinglish' or 'auto'), then English."""
    users = [m.get("content", "") for m in messages if m.get("role") == "user"]
    detected = detect(users[-1]) if users else "unknown"
    lang = detected
    if lang == "unknown":
        for u in reversed(users[:-1]):
            lang = detect(u)
            if lang != "unknown":
                break
    if lang == "unknown":
        lang = requested if requested in ("en", "hinglish") else "en"
    return detected, ("hinglish" if lang in ("hinglish", "devanagari") else "en")
