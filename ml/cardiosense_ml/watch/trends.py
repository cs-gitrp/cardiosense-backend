"""What a pile of watch strips says when you look at them together, and what it cannot say.

One 30-second strip answers "what was happening then". A year of them could answer "what has been happening" - but only
carefully, because the set is not a sample of your heart. People record when they feel something, when a watch tells
them to, and when they remember; the quiet weeks are missing by construction. So everything here is a count of what
was recorded, never a rate per day of anything, and `limits` travels with the numbers so a page cannot show them bare.

What it does say, all of it checkable against the strips themselves:
  - how many strips, over what span, and how much heart there is in total;
  - the heart rate recorded over time, as a median per strip;
  - how often the watch gave each of its own labels, and how often it declined to classify;
  - **where the watch and this reading disagree** - the most useful thing a diary holds, and the only place a person
    can see that two readers of the same recording can differ;
  - extra beats: how many strips had any, and the most in one strip;
  - how many strips were too noisy to read, which is a fact about the recordings, not about the heart.
"""
from __future__ import annotations

from datetime import datetime, timezone

MIN_STRIPS = 2            # one strip is a reading, not a trend
NOISY = 0.5                      # a strip with this share of its segments flagged is "hard to read"
WARNS_ONLY = "baseline wander"   # explain.segment_noise does not count this as noise either

LIMITS = [
    "These are the recordings you took, not a sample of your heart: people record when they feel something, when the "
    "watch asks them to, and when they remember. The quiet times are missing, so nothing here is a rate per day.",
    "Each strip is about 30 seconds of one lead from your wrist. A normal strip does not mean a normal day, and the "
    "gaps between strips hold no information at all.",
    "Where this reading and the watch disagree, neither is a diagnosis. Both are reading the same short recording, "
    "and a doctor looking at it may say something different from either.",
]


def _when(recorded: str | None) -> datetime | None:
    """The moment a strip was recorded, always timezone-aware. A file that gives a time with no offset (some exports
    do) is read as UTC, purely so strips can be put in order: mixing aware and naive times raises, and sorting a
    diary must not depend on which app wrote the file."""
    if not recorded:
        return None
    try:
        when = datetime.fromisoformat(recorded)
    except (ValueError, TypeError):
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _order(strip: dict) -> tuple:
    """Dated strips first, in time order; undated ones last, keeping the order they arrived in."""
    when = _when(strip.get("recorded"))
    return (when is None, when or datetime.min.replace(tzinfo=timezone.utc))


def _median(values: list[float]) -> float | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    mid = len(v) // 2
    return float(v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2)


def _rhythm_call(strip: dict) -> str | None:
    """What this reading made of the strip: the rhythm finding it called likely, or "no finding called likely"."""
    r = strip.get("rhythm") or {}
    if r.get("status") in (None, "refused", "unavailable", "withheld"):
        return None
    likely = [s["code"] for s in (r.get("statements") or []) if s.get("call") == "likely"]
    return ", ".join(sorted(likely)) if likely else "no finding called likely"


def _afib_call(strip: dict) -> str | None:
    """What this reading said about AFIB: "likely", "unlikely", "possible", or None when it said nothing.

    None and "possible" are abstentions. A reading that could not tell has not contradicted the watch, and saying
    it did would put a disagreement on the page that neither reader made."""
    r = strip.get("rhythm") or {}
    if r.get("status") in (None, "refused", "unavailable", "withheld"):
        return None
    for st in r.get("statements") or []:
        if st.get("code") == "AFIB":
            return st.get("call")
    return None


def _hard_to_read(strip: dict) -> bool:
    """Noisy on at least NOISY of its segments, counted the way `explain.segment_noise` counts it: baseline
    wander alone does not make a segment noisy there ("warns only"), and the site shows that verdict, so counting
    it here would have the diary call a strip hard to read that the strip's own page calls clean."""
    segments = ((strip.get("noise") or {}).get("segments")) or []
    if not segments:
        return False
    bad = sum(1 for s in segments if [i for i in (s.get("issues") or []) if i != WARNS_ONLY])
    return bad / len(segments) >= NOISY


def trends(strips: list[dict]) -> dict | None:
    """A diary across strips, or None when there are too few to be one."""
    dated = [s for s in strips if _when(s.get("recorded"))]
    if len(strips) < MIN_STRIPS:
        return None

    times = sorted(_when(s["recorded"]) for s in dated)
    by_label: dict[str, int] = {}
    by_call: dict[str, int] = {}
    disagreements: list[dict] = []
    rates: list[dict] = []
    extra_beats: list[int] = []
    hard = 0

    for s in sorted(strips, key=_order):
        label = ((s.get("watch") or {}).get("label")) or "not given"
        by_label[label] = by_label.get(label, 0) + 1
        call = _rhythm_call(s)
        if call is not None:
            by_call[call] = by_call.get(call, 0) + 1
        bpm = (s.get("rate") or {}).get("average_bpm")
        if bpm is not None:
            rates.append({"recorded": s.get("recorded"), "bpm": round(float(bpm), 1)})
        extra_beats.append(int(((s.get("beats") or {}).get("early_beats")) or 0))
        if _hard_to_read(s):
            hard += 1
        kind = (s.get("watch") or {}).get("kind")
        if call and kind in ("sinus", "af"):
            # Both readers have to have committed. The watch has (sinus or af); this reading has only if it called
            # AFIB likely or unlikely. "Could not tell" is an abstention, and listing it as a disagreement would
            # tell someone their watch and this reading contradict each other when one of them never spoke.
            afib = _afib_call(s)
            contradicts = afib == "unlikely" if kind == "af" else afib == "likely"
            if contradicts:
                disagreements.append({"recorded": s.get("recorded"), "file": s.get("file"),
                                      "watch_said": label, "this_reading_said": call})

    span = {"first": times[0].isoformat() if times else None,
            "last": times[-1].isoformat() if times else None,
            "days": round((times[-1] - times[0]).total_seconds() / 86400, 1) if len(times) > 1 else 0.0,
            "strips_without_a_date": len(strips) - len(dated)}

    return {
        "strips": len(strips),
        "span": span,
        "recorded_seconds": round(sum(float(s.get("seconds") or 0) for s in strips), 1),
        "heart_rate": {"per_strip": rates, "median_bpm": _median([r["bpm"] for r in rates]),
                       "lowest_bpm": min((r["bpm"] for r in rates), default=None),
                       "highest_bpm": max((r["bpm"] for r in rates), default=None),
                       "what_it_is": "the average rate of each strip, in the order they were recorded"},
        "watch_said": by_label,
        "this_reading_said": by_call,
        "disagreements": disagreements,
        "extra_beats": {"strips_with_any": sum(1 for n in extra_beats if n),
                        "most_in_one_strip": max(extra_beats, default=0),
                        "total": sum(extra_beats)},
        "hard_to_read": {"strips": hard,
                         "what_it_is": f"strips where at least {NOISY:.0%} of the five-second segments had a noise "
                                       "problem: a fact about the recording, not about the heart"},
        "limits": LIMITS,
    }
