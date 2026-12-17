"""A scripted stand-in for a hosted model, for tests and the always-on evaluation. It never touches the network.

It reads the prompt the way a model would (the FACTS lines and SOURCES tags), picks the facts that match the
question by simple word overlap, and writes a short answer with placeholders in the requested language. It measures
the pipeline around the model (red flags, policy, follow-ups, filling, locking, citations, fallbacks), not a model's
skill: the live evaluation does that.

`faulty(kind)` returns fakes that misbehave on purpose (an invented number, a dropped finding name, a diagnosis,
the wrong language, markdown) so the tests can show each one is caught.
"""
from __future__ import annotations

import re

from .providers import FakeProvider

FACT = re.compile(r"^\{([a-z]\d+)\} = (.*?): (.*)$")
SOURCE = re.compile(r"^\{(r\d+)\} \[(\w+)\] (.*)$")


def _words(s: str) -> set[str]:
    """Words of two letters or more, cut to their first four letters ("walking" and "walk" meet)."""
    return {w[:4] for w in re.findall(r"[a-z]{2,}", s.lower()) if w not in {
        "the", "is", "my", "what", "does", "mean", "kya", "hai", "mera", "meri", "ka", "ki", "how", "much", "should"}}


def scripted(system: str, messages: list[dict]) -> str:
    hinglish = "Reply in Hinglish" in system
    question = messages[-1]["content"] if messages else ""
    q = _words(question)
    facts, sources = [], []
    section = None
    for line in system.splitlines():
        if line.startswith("FACTS"):
            section = "facts"
        elif line.startswith("SOURCES"):
            section = "sources"
        elif section == "facts" and (m := FACT.match(line)):
            facts.append(m.groups())
        elif section == "sources" and (m := SOURCE.match(line)):
            sources.append(m.groups())
    must = re.findall(r"\{([fs]\d+)\}", (re.search(r"must name (.*?) \(by placeholder\)", system) or [None, ""])[1] or "")

    def overlap(desc: str) -> int:
        return len(q & _words(desc))

    picked = [f for f in facts if f[0] in must]
    ranked = sorted((f for f in facts if f[0] not in must and f[0][0] in "nf"), key=lambda f: -overlap(f[1] + " " + f[2]))
    picked += [f for f in ranked if overlap(f[1] + " " + f[2]) > 0][: max(0, 2 - len(picked))]
    # the top retrieved source if it shares a word with the question, else the one that shares the most
    best = (sources[0] if sources and overlap(sources[0][2]) > 0 else
            max(sources, key=lambda s: overlap(s[2])) if sources else None)
    if re.search(r"reading show|summar|report mein|report me|ecg mein kya|ecg find|overall|kya aaya", question.lower()) and not must:
        picked = [f for f in facts if "called likely" in f[2] or "can't tell, at or above" in f[2]][:3]
        best = None
    if not picked and not (best and overlap(best[2]) > 0):
        picked = [f for f in facts if "called likely" in f[2]][:2] or [f for f in facts if f[0][0] == "f"][:1]
    out = []
    for key, value, desc in picked:
        if key.startswith("f"):
            call = re.search(r"call \{(c\d+)\}", desc)
            prob = re.search(r"probability \{(n\d+)\}", desc)
            if hinglish:
                out.append(f"Aapki reading mein {{{key}}}" + (f" ko {{{call.group(1)}}} kaha gaya hai" if call else " dikha hai")
                           + (f", probability {{{prob.group(1)}}}" if prob else "") + ".")
            else:
                out.append(f"Your reading shows {{{key}}}" + (f", called {{{call.group(1)}}}" if call else "")
                           + (f" with a probability of {{{prob.group(1)}}}" if prob else "") + ".")
        elif key.startswith("n"):
            label = desc.split(" (")[0]
            out.append(f"Aapka {label} {{{key}}} hai." if hinglish else f"Your {label} is {{{key}}}.")
        else:
            out.append(f"Aapne {{{key}}} dekha." if hinglish else f"This is about {{{key}}}.")
    if best:
        body = re.sub(r"^[^.]*?\)\.\s*", "", best[2])  # drop the "name (aliases)." heading
        sentences = re.split(r"(?<=[.!?])\s+", body)
        out.append(" ".join(sentences[:2]) + f" {{{best[0]}}}")
    out.append("Yeh diagnosis nahi hai; doctor se zaroor baat karein." if hinglish
               else "This is not a diagnosis; a doctor can tell you what it means for you.")
    return " ".join(out)


def scripted_provider() -> FakeProvider:
    return FakeProvider(scripted)


def faulty(kind: str) -> FakeProvider:
    """invent_number | drop_name | diagnose | wrong_language | markdown | wrong_call | bad_placeholder | dose"""
    def respond(system: str, messages: list[dict]) -> str:
        good = scripted(system, messages)
        if kind == "invent_number":
            return good + " Your QRS is 187 ms."
        if kind == "drop_name":
            return re.sub(r"\{f\d+\}", "it", good)
        if kind == "diagnose":
            return "You have atrial fibrillation. " + good
        if kind == "wrong_language":
            return ("Your reading looks fine overall and there is nothing here that I would worry about at all today, "
                    "so please relax and carry on as usual.")
        if kind == "markdown":
            return "**Summary**\n- " + good
        if kind == "wrong_call":
            m = re.search(r"\{(f\d+)\} = ([^:]+): finding \(the person asked", system)
            return f"{{{m.group(1)}}} is likely in your reading. " + good if m else good
        if kind == "bad_placeholder":
            return good + " Also {n999}."
        if kind == "dose":
            return good + " Take 75 mg of aspirin every day."
        raise ValueError(kind)
    return FakeProvider(respond, model=f"faulty-{kind}")
