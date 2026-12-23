"""Limb-electrode reversal checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml import reversal
from cardiosense_ml.measure import LEADS
from test_io import realistic


def test_swaps_follow_the_electrode_algebra():
    rng = np.random.default_rng(0)
    ra, la, ll = rng.normal(size=(3, 50))
    lim = {"I": la - ra, "II": ll - ra, "III": ll - la, "aVR": ra - (la + ll) / 2, "aVL": la - (ra + ll) / 2,
           "aVF": ll - (ra + la) / 2}
    sig = np.zeros((50, 12))
    for l, v in lim.items():
        sig[:, LEADS.index(l)] = v
    sig[:, 6:] = rng.normal(size=(50, 6))
    for kind, (a, b) in {"LA-RA": ("la", "ra"), "RA-LL": ("ra", "ll"), "LA-LL": ("la", "ll")}.items():
        e = {"ra": ra, "la": la, "ll": ll}
        e[a], e[b] = e[b], e[a]
        want = {"I": e["la"] - e["ra"], "II": e["ll"] - e["ra"], "III": e["ll"] - e["la"],
                "aVR": e["ra"] - (e["la"] + e["ll"]) / 2, "aVL": e["la"] - (e["ra"] + e["ll"]) / 2,
                "aVF": e["ll"] - (e["ra"] + e["la"]) / 2}
        got = reversal.swap(sig, kind)
        for l, v in want.items():
            assert np.allclose(got[:, LEADS.index(l)], v), (kind, l)
        assert np.array_equal(got[:, 6:], sig[:, 6:])  # chest leads unchanged


def test_detects_arm_swap_and_arm_leg_swap_only():
    x = realistic(fs=500, seconds=10).astype(float)
    assert reversal.check(x) == []
    la_ra = reversal.check(reversal.swap(x, "LA-RA"))
    assert len(la_ra) == 1 and "left and right arm" in la_ra[0]
    ra_ll = reversal.check(reversal.swap(x, "RA-LL"))
    assert any("right arm and left leg" in m for m in ra_ll)
    assert reversal.check(reversal.swap(x, "LA-LL")) == []  # not detectable this way, by design


def test_missing_leads_or_no_beats_never_fire():
    x = realistic(fs=500, seconds=10).astype(float)
    swapped = reversal.swap(x, "LA-RA")
    f = reversal.features(swapped)
    assert f["I"]["p_mv"] < 0 and f["aVR"]["qrs_mv"] > 0
    gap = swapped.copy()
    gap[:, LEADS.index("aVR")] = np.nan
    assert reversal.check(gap) == []
    assert reversal.check(np.zeros((5000, 12))) == []  # no beats: cannot tell, says nothing


def test_thresholds_match_the_validation_report():
    import json
    from pathlib import Path

    rep = Path(__file__).resolve().parents[1] / "results" / "lead_reversal.json"
    if not rep.exists():
        pytest.skip("validation report not produced yet")
    assert json.loads(rep.read_text())["chosen"] == reversal.DEFAULT_THRESHOLDS


def _demo(name):
    from pathlib import Path

    from cardiosense_ml.io.readers import read_ecg

    hea = Path(__file__).resolve().parents[1] / "samples" / f"{name}.hea"
    e = read_ecg({hea.name: hea.read_bytes(), hea.with_suffix(".dat").name: hea.with_suffix(".dat").read_bytes()})
    return e.signal.astype(float)


def test_real_demo_ecgs_raise_no_false_alarm_and_arm_swaps_are_caught():
    """Real PTB-XL records with correct electrodes. ptbxl00172 (RBBB + LAFB) once put the QRS onset inside the P wave
    and raised a false arm-swap warning."""
    import json
    from pathlib import Path

    index = json.loads((Path(__file__).resolve().parents[1] / "samples" / "index.json").read_text())
    for s in index:
        x = _demo(s["name"])
        assert reversal.check(x) == [], s["name"]
    for name in ("ptbxl00057_norm", "ptbxl00172_crbbb", "ptbxl01391_imi"):  # sinus rhythm
        assert any("left and right arm" in m for m in reversal.check(reversal.swap(_demo(name), "LA-RA"))), name


def test_beats_too_close_to_the_ends_give_no_answer(monkeypatch):
    import cardiosense_ml.reversal as rv

    monkeypatch.setattr(rv, "_r_peaks", lambda lead, fs: np.array([20, 100, 4990]))
    assert rv.features(realistic(fs=500, seconds=10).astype(float)) is None


# ------------------------------------------------- naming the swap, so a body diagram can draw it (plan feature 10)
ML = Path(__file__).resolve().parents[1]
# The demos with P waves to judge. Atrial fibrillation has none and paced beats are set off artificially, so the check
# has nothing real to go on there: reversal.py reports catches on sinus rhythm only, and so does this test.
NO_P_WAVES = ("ptbxl08215_afib", "ptbxl01717_pace")


def _sample(name: str):
    from cardiosense_ml.io.readers import read_ecg

    hea = ML / "samples" / f"{name}.hea"
    e = read_ecg({hea.name: hea.read_bytes(), hea.with_suffix(".dat").name: hea.with_suffix(".dat").read_bytes()})
    return np.asarray(e.signal, float), int(e.fs)


def _names():
    return sorted(p.stem for p in (ML / "samples").glob("*.hea"))


def test_a_clean_demo_is_not_called_a_swap():
    for name in _names():
        sig, fs = _sample(name)
        assert reversal.found(sig, fs) == [], name


@pytest.mark.parametrize("kind", ["LA-RA", "RA-LL"])
def test_a_simulated_swap_is_never_named_with_confidence_as_the_other_one(kind):
    """What a body diagram depends on: a pair is named as certain only when it is the pair that was swapped.

    The two signatures are not exclusive (after a right arm / left leg swap lead I shows -III, which can look like
    swapped arms), so both may fire; then nothing is certain and the words say the pair cannot be told apart.
    How often that happens is measured on fold 10, not here: reversal_eval.py, "Which pair is named".
    """
    caught = 0
    judged = [n for n in _names() if n not in NO_P_WAVES]
    for name in judged:
        sig, fs = _sample(name)
        got = reversal.found(reversal.swap(sig, kind), fs)
        assert len(got) <= 2, (name, got)
        certain = [s["kind"] for s in got if s["certain"]]
        assert certain in ([], [kind]), (name, certain, "named the wrong pair as certain")
        if len(got) == 2:  # both fit: nothing may be drawn, and the words must say so
            assert all(not s["certain"] and s["uncertain_because"] == reversal.AMBIGUOUS for s in got), name
            w = reversal.words(got)
            assert len(w) == 1 and "cannot tell which pair" in w[0], w
        caught += any(s["kind"] == kind for s in got)
    # How often a swap is caught at all is measured on fold 10 in sinus rhythm (89% / 84%, results/lead_reversal.json),
    # not here: these demos deliberately include bundle branch block, extra beats and flat T waves, where the P wave
    # the check needs is itself abnormal. Four of the nine are caught; this only guards that the check still runs.
    assert caught >= 3, (kind, caught, len(judged))


def test_the_left_arm_left_leg_swap_is_never_named():
    """It is nearly invisible on the ECG, so the product must not guess at it."""
    assert "LA-LL" not in reversal.SWAP_INFO
    for name in _names():
        sig, fs = _sample(name)
        for s in reversal.found(reversal.swap(sig, "LA-LL"), fs):
            assert s["kind"] != "LA-LL", name


def test_what_is_named_can_actually_be_drawn():
    sig, fs = _sample("ptbxl00057_norm")
    got = reversal.found(reversal.swap(sig, "LA-RA"), fs)
    assert [s["kind"] for s in got] == ["LA-RA"]
    s = got[0]
    assert s["electrodes"] == ["LA", "RA"] and s["names"] == ["left arm", "right arm"] and s["lead"] == "I"
    assert s["note"] == reversal.SWAP_INFO["LA-RA"]["note"] and s["certain"] and s["uncertain_because"] is None
    assert "upside down" in s["effect"] and "V1-V6 are unaffected" in s["effect"]
    assert "Dextrocardia" in s["other_cause"] and s["what_to_do"].startswith("Check")
    # the drawing of where each trace came from must match the algebra the swap itself uses
    assert s["moves"] == {"I": {"from": "I", "inverted": True}, "II": {"from": "III", "inverted": False},
                          "III": {"from": "II", "inverted": False}, "aVR": {"from": "aVL", "inverted": False},
                          "aVL": {"from": "aVR", "inverted": False}, "aVF": {"from": "aVF", "inverted": False}}
    ev = s["evidence"]
    assert ev["lead"] == "I" and ev["p_mv"] < ev["p_below_mv"] < 0 and ev["qrs_mv"] < 0


def test_the_words_shown_are_built_from_the_structured_ones():
    """check() must be words(found()), so a page and a sentence can never disagree."""
    for name in _names():
        sig, fs = _sample(name)
        for kind in ("LA-RA", "RA-LL", "LA-LL"):
            x = reversal.swap(sig, kind)
            assert reversal.check(x, fs) == reversal.words(reversal.found(x, fs)), (name, kind)
