"""Retrieval over what the guide may quote: the findings library (71 statements), the habits, the glossary and the
served models' cards. BM25 over a small, fixed corpus (about 150 chunks), no dependencies.

Why BM25 and not embeddings: the corpus is small and term-heavy (QT, QRS, RBBB, "seene", "neend"), so exact terms
carry the signal; BM25 is deterministic (the same question always gets the same chunks, which the evaluation needs),
runs in well under a millisecond, and needs no model download or memory on a free server. Hinglish works because
every chunk is indexed with its Hinglish text too, and a short synonym list maps everyday Hindi words onto the
English terms ("dhadkan" -> heart rate, "neend" -> sleep). Questions about a named finding are also matched by the
finding's codes and aliases, which pins its chunk to the top.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from . import library

STOP = set("""a an the is are was were am be been of in on at for with from by to and or but not no yes it its this that
these those my your our me you i we they he she do does did have has had what which who how why when where can could
should would will shall may might must about into than then there here so if just also very much many any some all
hai h hy kya ka ki ke ko se me mein mai aur bhi ye yeh woh wo mera meri mere mujhe aap apka aapka aapki tum nahi nhi
kaise kese kuch kch agar agr to toh ho hota hoti raha rha rahi rhi tha thi please plz pls tell explain mean means
meaning batao btao samjhao smjhao bataiye matlab mtlb""".split())
SYNONYMS = {
    "dhadkan": ["heart", "rate", "beat"], "dhadkane": ["heart", "rate", "beat"], "nabz": ["pulse", "rate"],
    "dil": ["heart"], "hart": ["heart"], "neend": ["sleep"], "sona": ["sleep"], "namak": ["salt"],
    "khana": ["food", "diet"], "sabzi": ["vegetables"], "sharaab": ["alcohol"], "daru": ["alcohol"],
    "cigarette": ["tobacco", "smoking"], "smoke": ["tobacco", "smoking"], "smoking": ["tobacco"], "gutkha": ["tobacco"],
    "chalna": ["walk", "move", "activity"], "walk": ["move", "activity"], "exercise": ["activity", "move"],
    "gym": ["activity", "move", "exercise"], "kasrat": ["exercise", "activity"], "yoga": ["stress", "activity"],
    "tension": ["stress"], "chinta": ["stress"], "bp": ["blood", "pressure"], "sugar": ["diabetes", "blood"],
    "chauda": ["wide"], "lamba": ["long"], "lambi": ["long"], "tez": ["fast"], "dheemi": ["slow"], "dheema": ["slow"],
    "accuracy": ["auc", "test"], "accurate": ["auc", "test"], "trust": ["auc", "test"], "bharosa": ["auc", "test"],
    "reliable": ["auc", "test"], "sahi": ["auc", "test"], "spike": ["qrs"], "fibrillation": ["afib"],
    "khatra": ["care", "serious"], "khatarnak": ["care", "serious"], "serious": ["care"], "worry": ["care"],
    "wave": ["waves"], "waves": ["wave"],
}


def tokens(text: str) -> list[str]:
    out: list[str] = []
    for w in re.findall(r"[a-z0-9_/']+|[ऀ-ॿ]+", text.lower().replace("’", "'")):
        w = w.strip("'")
        if not w or w in STOP:
            continue
        orig = w
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        out.append(w)
        out += SYNONYMS.get(orig, SYNONYMS.get(w, []))
    return out


@dataclass
class Chunk:
    id: str
    kind: str                       # finding | habit | glossary | model_card
    text: dict                      # {"en": ..., "hinglish": ...}
    cite: dict
    codes: list[str] = field(default_factory=list)
    numbers_text: str = ""          # the text whose numbers become allowed when the chunk is used
    aliases: list[str] = field(default_factory=list)  # what people call it (site pages and general topics only)


def _finding_chunks() -> list[Chunk]:
    snap = library.snapshot()
    care = snap["care"]
    out = []
    for f in snap["findings"]:
        name = library.name_of(f["code"])
        srcs = [dict(id=s, **(library.source(s) or {})) for s in f["sources"]]
        en = f"{name} ({f['code']}). {f['me']['en']} How to spot it: {f['spot']} If a reading calls it likely: {care['en'][f['care']]}"
        hi = f"{name} ({f['code']}). {f['me']['hinglish']} Agar reading isse likely kahe: {care['hinglish'][f['care']]}"
        out.append(Chunk(f"finding:{f['code']}", "finding", {"en": en, "hinglish": hi},
                         {"kind": "library", "code": f["code"], "label": name, "sources": srcs,
                          "url": srcs[0].get("url") if srcs else None},
                         [f["code"]], en + " " + hi))
    return out


def _habit_chunks() -> list[Chunk]:
    out = []
    for h in library.snapshot()["habits"]:
        srcs = [dict(id=s, **(library.habit_source(s) or {})) for s in h["sources"]]
        en = f"{h['en']['title']}. {library.fill_slots(h['en']['body'], h['slots'])}"
        hi = f"{h['hinglish']['title']}. {library.fill_slots(h['hinglish']['body'], h['slots'])}"
        out.append(Chunk(f"habit:{h['id']}", "habit", {"en": en, "hinglish": hi},
                         {"kind": "habit", "id": h["id"], "label": h["en"]["title"], "sources": srcs,
                          "url": srcs[0]["url"] if srcs else None}, [], en + " " + hi))
    return out


def _glossary_chunks() -> list[Chunk]:
    out = []
    for g in library.glossary():
        srcs = [dict(id=s, **(library.source(s) or {"title": "CardioSense model card"})) for s in g["sources"]]
        en = f"{g['id'].replace('_', ' ')} ({', '.join(g['aliases'][:4])}). {g['en']}"
        hi = f"{g['id'].replace('_', ' ')} ({', '.join(g['aliases'][:4])}). {g['hinglish']}"
        out.append(Chunk(f"glossary:{g['id']}", "glossary", {"en": en, "hinglish": hi},
                         {"kind": "glossary", "id": g["id"], "field": g["field"], "label": g["en"].split(".")[0],
                          "sources": srcs, "url": next((s.get("url") for s in srcs if s.get("url")), None)},
                         [], en + " " + hi + " " + " ".join(g["aliases"])))
    return out


def _model_card_chunks() -> list[Chunk]:
    out = []
    for b in library.SERVED_BUNDLES:
        card = library.bundle(b)
        if not card:
            continue
        test = card.get("test") or {}
        auc, ci = test.get("macro_auc"), test.get("macro_auc_ci95") or {}
        en = (f"Model {card['name']} {card['version']}: tested on {test.get('dataset', 'PTB-XL fold 10')}; "
              f"test AUC over all {len(card.get('statements', []))} findings {auc:.3f}"
              + (f" (95% CI {ci['low']:.3f}-{ci['high']:.3f})" if ci.get("low") else "")
              + f". Cut-offs: {card.get('threshold_rule', '')}. Limitations: {' '.join(card.get('limitations', []))} "
              f"Intended use: {card.get('intended_use', '')}") if auc is not None else ""
        if not en:
            continue
        out.append(Chunk(f"model:{card['name']}", "model_card", {"en": en, "hinglish": en},
                         {"kind": "model_card", "bundle": card["name"], "version": card["version"],
                          "field": "test.macro_auc", "label": f"{card['name']} model card"}, [], en))
    return out


def _site_chunks() -> list[Chunk]:
    out = [Chunk(f"site:{e['id']}", "site", {"en": e["en"], "hinglish": e["hinglish"]},
                 {"kind": "site", "id": e["id"], "label": e["title"], "url": e["path"]}, [],
                 " ".join([e["title"], *e["aliases"], e["en"], e["hinglish"]]), e["aliases"]) for e in library.site()["pages"]]
    for t in library.site()["topics"]:
        out.append(Chunk(f"{t['kind']}:{t['id']}", t["kind"], {"en": t["en"], "hinglish": t["hinglish"]},
                         {"kind": t["kind"], "id": t["id"], "label": t["title"], "sources": t["sources"],
                          "url": t["sources"][0]["url"]}, t["codes"],
                         " ".join([t["title"], *t["aliases"], t["en"], t["hinglish"]]), t["aliases"]))
    return out


@lru_cache(maxsize=2)
def corpus(site: bool = False) -> tuple[Chunk, ...]:
    """The reading's corpus; with `site`, also the website's pages and the general topics (kept apart so that answers
    about a reading rank exactly as before)."""
    return tuple(_finding_chunks() + _habit_chunks() + _glossary_chunks() + _model_card_chunks()
                 + (_site_chunks() if site else []))


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(map(len, docs)) / max(1, len(docs))
        self.tf = [Counter(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: list[str], i: int) -> float:
        tf, dl = self.tf[i], len(self.docs[i])
        s = 0.0
        for t in set(query):
            f = tf.get(t)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return s


@lru_cache(maxsize=2)
def _index(site: bool = False) -> BM25:
    return BM25([tokens(c.numbers_text + " " + " ".join(c.codes)) for c in corpus(site)])


HABIT_TERMS = {"sleep", "salt", "food", "diet", "vegetables", "alcohol", "tobacco", "smoking", "smok", "walk", "move",
               "activity", "exercise", "stress", "blood", "pressure", "diabetes", "sugar", "habit", "lifestyle", "yoga"}


def _says_alias(query: str, c: Chunk) -> bool:
    """Whether the question contains, word for word, a phrase people use for this chunk's page or topic."""
    said = library.norm_text(query)
    return any(" " in a and f" {a} " in said for a in c.aliases)


def alias_phrase(query: str) -> bool:
    """Whether the question is, or contains, a phrase people use for some page or topic. Such a phrase is evidence even
    when the question has no content words of its own ("do they have what i have"), which is why _find() consults it."""
    return any(_says_alias(query, c) for c in corpus(True))


def search(query: str, k: int = 4, codes: list[str] | tuple = (), min_score: float = 1.0,
           site: bool = False) -> list[tuple[Chunk, float]]:
    """The k best chunks for a question; chunks of the findings it names (codes) come first. A question about an
    everyday habit (sleep, salt, walking...) prefers the habit pages over findings that merely mention the word."""
    chunks, idx = corpus(site), _index(site)
    q = tokens(query)
    habit_q = bool(HABIT_TERMS & set(q))
    pinned = [(c, 99.0) for code in codes for c in chunks if code in c.codes][:k]
    seen = {c.id for c, _ in pinned}
    scored = sorted(((chunks[i], idx.score(q, i) * (1.5 if habit_q and chunks[i].kind == "habit" else 1.0))
                     for i in range(len(chunks))), key=lambda r: -r[1])
    if site:  # a phrase people use for a page ("where are my readings") says more than its separate words
        scored = sorted(((c, s + 6.0 * _says_alias(query, c)) for c, s in scored), key=lambda r: -r[1])
    rest = [(c, s) for c, s in scored if s >= min_score and c.id not in seen]
    return (pinned + rest)[:k]
