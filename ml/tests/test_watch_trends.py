"""The watch diary: what a pile of strips says together, and the claims it must refuse to make."""
from __future__ import annotations

import pytest

from cardiosense_ml.watch.trends import MIN_STRIPS, WARNS_ONLY, trends


def a_strip(recorded="2026-12-01T10:00:00+05:30", label="Sinus Rhythm", kind="sinus", bpm=70.0,
            likely=(), unlikely=(), possible=(), status="ok", early=0, noisy_segments=0, segments=6,
            seconds=30.0, file="ecg.csv", issue="very noisy"):
    """`issue` is a real one from measure._lead_issues: "very noisy", "clipped", "implausible amplitude" or
    "baseline wander" - and that last one is the only one explain.segment_noise declines to count as noise."""
    statements = ([{"code": c, "call": "likely"} for c in likely]
                  + [{"code": c, "call": "unlikely"} for c in unlikely]
                  + [{"code": c, "call": "possible"} for c in possible])
    return {
        "file": file, "recorded": recorded, "seconds": seconds,
        "watch": {"label": label, "kind": kind, "classified": kind in ("sinus", "af")},
        "rate": {"average_bpm": bpm},
        "beats": {"early_beats": early},
        "noise": {"segments": [{"issues": [issue] if i < noisy_segments else []} for i in range(segments)]},
        "rhythm": {"status": status, "statements": statements},
    }


# ---------------------------------------------------------------------------- one strip is not a trend

def test_a_single_strip_gets_no_diary():
    assert trends([a_strip()]) is None
    assert trends([]) is None
    assert trends([a_strip(), a_strip()]) is not None
    assert MIN_STRIPS == 2


# ------------------------------------------------------------------------------------- what it counts

def test_the_span_is_the_recordings_own_dates():
    t = trends([a_strip(recorded="2026-10-02T08:00:00+05:30"),
                a_strip(recorded="2026-12-20T07:10:00+05:30")])
    assert t["span"]["first"].startswith("2026-10-02") and t["span"]["last"].startswith("2026-12-20")
    assert t["span"]["days"] == pytest.approx(78.96, abs=0.1)
    assert t["strips"] == 2


def test_strips_without_a_date_are_counted_not_dropped():
    """A file whose date could not be read still happened; it must not vanish from the count."""
    t = trends([a_strip(), a_strip(recorded=None), a_strip(recorded="not a date")])
    assert t["strips"] == 3 and t["span"]["strips_without_a_date"] == 2


def test_the_heart_rate_is_per_strip_in_the_order_recorded():
    t = trends([a_strip(recorded="2026-12-03T10:00:00+05:30", bpm=100),
                a_strip(recorded="2026-12-01T10:00:00+05:30", bpm=60),
                a_strip(recorded="2026-12-02T10:00:00+05:30", bpm=80)])
    assert [r["bpm"] for r in t["heart_rate"]["per_strip"]] == [60.0, 80.0, 100.0]
    assert t["heart_rate"]["median_bpm"] == 80.0
    assert (t["heart_rate"]["lowest_bpm"], t["heart_rate"]["highest_bpm"]) == (60.0, 100.0)


def test_the_watch_s_own_labels_are_counted_as_the_watch_wrote_them():
    t = trends([a_strip(label="Sinus Rhythm"), a_strip(label="Sinus Rhythm"),
                a_strip(label="Atrial Fibrillation", kind="af"),
                a_strip(label="Inconclusive", kind="inconclusive")])
    assert t["watch_said"] == {"Sinus Rhythm": 2, "Atrial Fibrillation": 1, "Inconclusive": 1}


def test_a_strip_with_no_label_is_called_not_given_rather_than_guessed():
    t = trends([a_strip(label=None), a_strip()])
    assert t["watch_said"]["not given"] == 1


def test_this_reading_s_own_calls_are_counted_separately():
    t = trends([a_strip(likely=("AFIB",)), a_strip(likely=()), a_strip(likely=())])
    assert t["this_reading_said"] == {"AFIB": 1, "no finding called likely": 2}


def test_a_strip_this_reading_could_not_read_is_left_out_of_its_counts():
    """Refused or unavailable is not a finding, and must not be counted as "nothing found"."""
    t = trends([a_strip(status="refused"), a_strip(status="unavailable"), a_strip(likely=())])
    assert t["this_reading_said"] == {"no finding called likely": 1}


def test_extra_beats_are_summarised_without_implying_a_rate():
    t = trends([a_strip(early=0), a_strip(early=3), a_strip(early=1)])
    assert t["extra_beats"] == {"strips_with_any": 2, "most_in_one_strip": 3, "total": 4}


def test_a_noisy_strip_is_called_hard_to_read_not_abnormal():
    t = trends([a_strip(noisy_segments=6, segments=6), a_strip(noisy_segments=0)])
    assert t["hard_to_read"]["strips"] == 1
    assert "about the recording, not about the heart" in t["hard_to_read"]["what_it_is"]


def test_a_mostly_clean_strip_is_not_called_hard_to_read():
    t = trends([a_strip(noisy_segments=2, segments=6), a_strip()])
    assert t["hard_to_read"]["strips"] == 0


# ------------------------------------------------------------------- where the two readers disagree

def test_a_disagreement_needs_both_readers_to_have_committed():
    """The watch says AF and this reading calls AFIB unlikely: two opinions, and they differ."""
    t = trends([a_strip(label="Atrial Fibrillation", kind="af", unlikely=("AFIB",)), a_strip()])
    assert len(t["disagreements"]) == 1
    d = t["disagreements"][0]
    assert d["watch_said"] == "Atrial Fibrillation" and d["this_reading_said"] == "no finding called likely"


def test_this_reading_declining_to_call_it_is_never_a_disagreement():
    """The mirror of the test below about the watch declining, and it was wrong here until 25 Dec 2026: a reading
    that called nothing, or called AFIB only "possible", has not contradicted the watch. Listing it would tell
    someone their watch and this reading disagree when one of them never spoke."""
    for kwargs in ({"likely": ()}, {"possible": ("AFIB",)}, {"likely": ("PVC",)}):
        t = trends([a_strip(label="Atrial Fibrillation", kind="af", **kwargs), a_strip()])
        assert t["disagreements"] == [], kwargs
    # and the same when the watch says sinus: "could not tell" is not "we found AF"
    for kwargs in ({"likely": ()}, {"possible": ("AFIB",)}, {"unlikely": ("AFIB",)}):
        t = trends([a_strip(label="Sinus Rhythm", kind="sinus", **kwargs), a_strip()])
        assert t["disagreements"] == [], kwargs


def test_a_disagreement_is_recorded_the_other_way_round_too():
    t = trends([a_strip(label="Sinus Rhythm", kind="sinus", likely=("AFIB",)), a_strip()])
    assert len(t["disagreements"]) == 1 and t["disagreements"][0]["this_reading_said"] == "AFIB"


def test_agreement_is_not_recorded_as_a_disagreement():
    t = trends([a_strip(label="Atrial Fibrillation", kind="af", likely=("AFIB",)),
                a_strip(label="Sinus Rhythm", kind="sinus", likely=())])
    assert t["disagreements"] == []


def test_a_watch_that_declined_to_classify_is_never_disagreed_with():
    """"Inconclusive" is the watch declining, not an opinion. Calling that a disagreement would put words in its
    mouth and make this reading look like the one that was right."""
    for kind, label in (("inconclusive", "Inconclusive"), ("poor_recording", "Poor Recording"),
                        ("high_rate", "Inconclusive High Heart Rate"), ("unclassified", "Unclassified")):
        t = trends([a_strip(label=label, kind=kind, likely=("AFIB",)), a_strip()])
        assert t["disagreements"] == [], kind


def test_a_disagreement_names_the_recording_so_it_can_be_opened():
    t = trends([a_strip(file="march.csv", recorded="2026-03-01T09:00:00+05:30", label="Atrial Fibrillation",
                        kind="af", unlikely=("AFIB",)), a_strip()])
    d = t["disagreements"][0]
    assert d["file"] == "march.csv" and d["recorded"].startswith("2026-03-01")


# -------------------------------------------------------------------------- the claims it must not make

def test_the_limits_travel_with_the_numbers():
    """A page cannot show these bare: the set is what somebody chose to record, not a sample of their heart."""
    t = trends([a_strip(), a_strip()])
    joined = " ".join(t["limits"]).lower()
    assert "not a sample of your heart" in joined
    assert "rate per day" in joined           # the thing it must never be read as
    assert "neither is a diagnosis" in joined
    assert len(t["limits"]) >= 3


def test_nothing_in_the_diary_is_a_per_day_rate():
    """Guard against a future field that divides by the span: the gaps hold no information."""
    t = trends([a_strip(recorded="2026-01-01T10:00:00+05:30"), a_strip(recorded="2026-12-01T10:00:00+05:30")])
    numbers = {k: v for k, v in t.items() if k != "limits"}   # the limits say "nothing here is a rate per day"
    flat = str(numbers).lower()
    for forbidden in ("per_day", "per day", "daily", "frequency", "episodes_per"):
        assert forbidden not in flat, forbidden


def test_baseline_wander_alone_does_not_make_a_strip_hard_to_read():
    """explain.segment_noise counts a segment noisy only for an issue other than baseline wander ("warns only"),
    and the strip's own page shows that verdict. The diary counted wander too until 25 Dec 2026, so a strip the
    site called clean could be listed as hard to read."""
    assert WARNS_ONLY == "baseline wander"
    t = trends([a_strip(noisy_segments=6, segments=6, issue=WARNS_ONLY), a_strip()])
    assert t["hard_to_read"]["strips"] == 0
    # a real issue on the same segments still counts
    t = trends([a_strip(noisy_segments=6, segments=6, issue="very noisy"), a_strip()])
    assert t["hard_to_read"]["strips"] == 1
