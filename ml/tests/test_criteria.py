"""Textbook criteria: wave labelling on synthetic beats, every rule (met / not met / not measurable), territories and
contiguity, sex- and age-specific thresholds, the agreement with the model, and the demo ECGs end to end."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml import criteria as C
from cardiosense_ml.measure import LEADS

MET, NOT, NA = C.MET, C.NOT_MET, C.NA
SAMPLES = Path(__file__).resolve().parents[1] / "samples"


# ------------------------------------------------------------------------------------------------------- helpers
def lead(**kw) -> dict:
    """A normal-looking lead (qRs-ish without the q) with every key the rules read."""
    d = {"q_mv": 0.0, "q_ms": 0.0, "qs": False, "r_mv": 1.0, "r_ms": 50.0, "s_mv": 0.3, "s_ms": 30.0,
         "r_prime_mv": 0.0, "r_prime": False, "r_peak_time_ms": 35.0, "terminal_s_ms": 30.0, "pattern": "Rs",
         "st_j_mv": 0.0, "st60_mv": 0.0, "t_mv": 0.3}
    d.update(kw)
    d["r_max_mv"] = max(d["r_mv"], d["r_prime_mv"])
    d.setdefault("qrs_p2p_mv", d["r_max_mv"] + max(d["s_mv"], d["q_mv"]))
    if "qrs_p2p_mv" not in kw:
        d["qrs_p2p_mv"] = d["r_max_mv"] + max(d["s_mv"], d["q_mv"])
    return d


def morph(missing=(), **leads) -> dict:
    out = {l: lead() for l in LEADS}
    for k, v in leads.items():
        out[k] = v
    for l in missing:
        out[l] = None
    return {"ok": True, "leads": out, "unusable": {l: "not recorded" for l in missing}}


def meas(qrs=90.0, axis=60.0, pr=160.0, qtc=420.0, hr=70.0, p=0.9) -> dict:
    return {"ok": True, "qrs_ms": qrs, "qrs_axis_deg": axis, "pr_ms": pr, "qtc_bazett_ms": qtc, "heart_rate_bpm": hr,
            "delineation": {"p_waves_probability": p}}


def rules(m=None, ms=None, sex=None, age=None) -> dict:
    return {r["rule"]: r for r in C.evaluate(m or morph(), ms or meas(), sex, age)}


def st(m=None, ms=None, sex=None, age=None) -> dict:
    return {k: r["status"] for k, r in rules(m, ms, sex, age).items()}


# --------------------------------------------------------------------------------------------- three-valued logic
def test_kleene_logic():
    assert C.t_and(True, True) is True and C.t_and(True, None) is None and C.t_and(None, False) is False
    assert C.t_or(False, False) is False and C.t_or(None, False) is None and C.t_or(None, True) is True
    assert C.t_not(None) is None and C.t_not(np.bool_(True)) is False
    assert C.t_cmp(None, ">", 1) is None and C.t_cmp(float("nan"), ">", 1) is None and C.t_cmp(2.0, ">", 1) is True
    assert C.t_any_threshold(2.4, ">", (2.0, 2.8)) is None and C.t_any_threshold(3.0, ">", (2.0, 2.8)) is True
    assert C.t_any_threshold(1.5, ">", (2.0, 2.8)) is False
    assert C.status(np.bool_(True)) == MET  # numpy booleans count


# ------------------------------------------------------------------------------------- wave labels on real shapes
FS = 500


def gauss(n, centre_ms, width_ms, amp):
    t = np.arange(n) * 1000.0 / FS
    return amp * np.exp(-0.5 * ((t - centre_ms) / width_ms) ** 2)


def beat(*waves, n=400):
    """A beat: QRS from 100 ms (sample 50) to 220 ms (sample 110) at most; ST/T after."""
    y = np.zeros(n)
    for c, w, a in waves:
        y += gauss(n, c, w, a)
    return y


def test_morphology_qr_and_r_peak_time():
    y = beat((115, 5, -0.2), (140, 8, 1.5), (170, 6, -0.3))  # q, R, s
    m = C.lead_morphology(y, 50, 100, FS)
    assert m["pattern"] == "qRs" and m["q_mv"] == pytest.approx(0.2, abs=0.02) and 10 <= m["q_ms"] <= 30
    assert m["r_peak_time_ms"] == pytest.approx(40, abs=2)  # 140 ms - onset 100 ms
    assert m["s_mv"] == pytest.approx(0.3, abs=0.03) and not m["qs"] and not m["r_prime"]


def test_morphology_rsr_prime_and_terminal_s():
    y = beat((115, 6, 0.4), (140, 7, -0.6), (175, 10, 1.2))  # rSR'
    m = C.lead_morphology(y, 50, 110, FS)
    assert m["r_prime"] and m["r_prime_mv"] == pytest.approx(1.2, abs=0.05) and m["pattern"] == "rSR'"
    assert m["r_peak_time_ms"] == pytest.approx(75, abs=2)  # to the R' peak, as the guideline measures it
    y = beat((120, 8, 0.8), (165, 14, -0.5))  # R then a broad terminal S (as in I/V6 in RBBB)
    m = C.lead_morphology(y, 50, 110, FS)
    assert m["terminal_s_ms"] > 40


def test_morphology_qs_and_small_notch_and_st_shift():
    m = C.lead_morphology(beat((150, 15, -1.0)), 50, 110, FS)
    assert m["qs"] and m["pattern"] == "QS" and m["q_mv"] == pytest.approx(1.0, abs=0.02) and m["r_peak_time_ms"] is None
    # a 10 uV dip between two humps is a notch, not two waves
    y = beat((130, 8, 1.0), (160, 8, 1.0), (145, 2, -0.6))
    y[y < 0] = -0.01
    assert C.lead_morphology(y, 50, 110, FS)["pattern"] == "R"
    # S wave then an elevated ST: the rise into the ST segment is not an R'
    y = beat((115, 6, 0.3), (140, 8, -1.0))
    y[90:] += np.clip(np.arange(len(y) - 90) * 0.03, 0, 0.3)
    m = C.lead_morphology(y, 50, 100, FS)
    assert not m["r_prime"] and m["st60_mv"] > 0.1


# ------------------------------------------------------------------------------------------------ bundle branches
def rbbb_morph(**over):
    leads = dict(V1=lead(r_mv=0.3, s_mv=0.4, r_prime_mv=0.9, r_prime=True, r_peak_time_ms=90, pattern="rSR'"),
                 I=lead(r_mv=0.8, r_ms=40, s_mv=0.4, terminal_s_ms=60), V6=lead(r_mv=1.0, r_ms=40, s_mv=0.4, terminal_s_ms=55))
    leads.update(over)
    return morph(**leads)


def test_complete_and_incomplete_rbbb():
    s = st(rbbb_morph(), meas(qrs=140))
    assert s["complete_rbbb"] == MET and s["incomplete_rbbb"] == NOT and s["ivcd"] == NOT
    s = st(rbbb_morph(), meas(qrs=114))
    assert s["complete_rbbb"] == NOT and s["incomplete_rbbb"] == MET and s["ivcd"] == NOT
    assert st(rbbb_morph(I=lead(r_ms=40, terminal_s_ms=20)), meas(qrs=140))["complete_rbbb"] == NOT  # short S in I
    # a pure, late R in V1 also qualifies (criterion 4)
    pure = rbbb_morph(V1=lead(r_mv=1.0, s_mv=0.0, r_peak_time_ms=70, pattern="R"))
    assert st(pure, meas(qrs=140))["complete_rbbb"] == MET
    assert st(rbbb_morph(missing=("V1",), V2=lead(r_prime=True, r_prime_mv=1.0)), meas(qrs=140))["complete_rbbb"] == MET
    r = rules(rbbb_morph(missing=("I",)), meas(qrs=140))["complete_rbbb"]
    assert r["status"] == NA and "I (not recorded)" in r["reason"]
    assert st(rbbb_morph(), meas(qrs=None))["complete_rbbb"] == NA
    assert st(rbbb_morph(), meas(qrs=100))["complete_rbbb"] == NOT  # QRS alone disproves it, whatever is missing


def lbbb_morph(**over):
    leads = dict(I=lead(r_mv=0.8, s_mv=0.0, r_peak_time_ms=70, pattern="R"),
                 aVL=lead(r_mv=0.7, s_mv=0.0, q_mv=0.05, q_ms=10, pattern="qR"),
                 V4=lead(r_mv=0.6, s_mv=0.3, r_peak_time_ms=70), V5=lead(r_mv=1.2, s_mv=0.0, r_peak_time_ms=75),
                 V6=lead(r_mv=1.4, s_mv=0.0, r_peak_time_ms=80), V1=lead(qs=True, q_mv=1.5, r_mv=0, s_mv=1.5, pattern="QS"))
    leads.update(over)
    return morph(**leads)


def test_complete_lbbb():
    s = st(lbbb_morph(), meas(qrs=150))
    assert s["complete_lbbb"] == MET and s["ivcd"] == NOT and s["complete_rbbb"] == NOT
    assert st(lbbb_morph(V6=lead(q_mv=0.1, q_ms=20, r_peak_time_ms=80)), meas(qrs=150))["complete_lbbb"] == NOT  # q in V6
    assert st(lbbb_morph(), meas(qrs=110))["complete_lbbb"] == NOT
    # RS in V5 from a displaced transition is allowed (guideline criterion 2); V6 still needs the late R peak
    rs5 = lbbb_morph(V5=lead(r_mv=0.3, s_mv=0.5, r_peak_time_ms=50))
    assert st(rs5, meas(qrs=150))["complete_lbbb"] == MET
    both_rs = lbbb_morph(V5=lead(r_mv=0.3, s_mv=0.5, r_peak_time_ms=50), V6=lead(r_mv=0.3, s_mv=0.5, r_peak_time_ms=50))
    assert st(both_rs, meas(qrs=150))["complete_lbbb"] == NOT
    assert st(lbbb_morph(missing=("V6",)), meas(qrs=150))["complete_lbbb"] == NA


def test_incomplete_lbbb_needs_lvh_voltage():
    big = lbbb_morph(V1=lead(qs=True, q_mv=2.0, s_mv=2.0, r_mv=0), V5=lead(r_mv=2.0, s_mv=0, r_peak_time_ms=75))
    assert st(big, meas(qrs=115))["incomplete_lbbb"] == MET  # Sokolow 4.0 mV
    assert st(lbbb_morph(), meas(qrs=115), sex="m")["incomplete_lbbb"] == NOT  # no LVH voltage


def test_ivcd():
    assert st(morph(), meas(qrs=116))["ivcd"] == MET
    assert st(morph(), meas(qrs=110))["ivcd"] == NOT  # > 110 ms
    assert st(morph(missing=C.CHEST), meas(qrs=116))["ivcd"] == NA  # cannot rule out bundle branch block
    assert st(morph(missing=("V1",)), meas(qrs=100))["ivcd"] == NOT


# ------------------------------------------------------------------------------------------- fascicles and axis
def test_lafb_lpfb_and_axis():
    rs = lambda: lead(r_mv=0.2, s_mv=0.9, pattern="rS")
    qr = lambda **k: lead(q_mv=0.1, q_ms=15, r_mv=0.9, s_mv=0.0, pattern="qR", **k)
    lafb = morph(aVL=qr(r_peak_time_ms=50), II=rs(), III=rs(), aVF=rs())
    s = st(lafb, meas(axis=-60, qrs=100))
    assert s["lafb"] == MET and s["left_axis_deviation"] == MET and s["right_axis_deviation"] == NOT
    assert st(lafb, meas(axis=-40, qrs=100))["lafb"] == NOT  # LAD but not beyond -45
    assert st(lafb, meas(axis=-60, qrs=130))["lafb"] == NOT
    assert st(morph(aVL=qr(r_peak_time_ms=40), II=rs(), III=rs(), aVF=rs()), meas(axis=-60))["lafb"] == NOT
    lpfb = morph(I=rs(), aVL=rs(), III=qr(), aVF=qr())
    s = st(lpfb, meas(axis=120, qrs=100))
    assert s["lpfb"] == MET and s["right_axis_deviation"] == MET and s["left_axis_deviation"] == NOT
    s = st(morph(), meas(axis=None))
    assert s["left_axis_deviation"] == s["right_axis_deviation"] == NA
    assert s["lafb"] == s["lpfb"] == NOT  # the lead patterns already disprove them
    assert "axis not measured" in rules(morph(), meas(axis=None))["right_axis_deviation"]["reason"]


# ------------------------------------------------------------------------------------------------- hypertrophy
def test_lvh_sokolow_lyon():
    m = morph(V1=lead(r_mv=0.2, s_mv=1.5), V5=lead(r_mv=2.2), V6=lead(r_mv=1.8))
    assert st(m)["lvh_sokolow_lyon"] == MET and st(m)["lvh_voltage"] == MET  # 1.5 + 2.2 = 3.7 > 3.5
    assert st(morph(aVL=lead(r_mv=1.2)))["lvh_sokolow_lyon"] == MET  # R aVL > 1.1
    assert st(morph(V1=lead(s_mv=1.0), V5=lead(r_mv=2.0)))["lvh_sokolow_lyon"] == NOT
    assert st(morph(missing=("V1",)))["lvh_sokolow_lyon"] == NA
    # V6 missing, but V1 + V5 already exceeds 3.5 mV
    assert st(morph(missing=("V6",), V1=lead(s_mv=1.6), V5=lead(r_mv=2.1)))["lvh_sokolow_lyon"] == MET


def test_cornell_is_sex_specific():
    m = morph(aVL=lead(r_mv=0.9), V3=lead(s_mv=1.5))  # 2.4 mV: above the women's 2.0, below the men's 2.8
    assert st(m, sex="f")["lvh_cornell"] == MET and st(m, sex="male")["lvh_cornell"] == NOT
    r = rules(m)["lvh_cornell"]
    assert r["status"] == NA and "sex unknown" in r["reason"]
    assert st(morph(aVL=lead(r_mv=1.0), V3=lead(s_mv=2.0)))["lvh_cornell"] == MET  # 3.0: met for either sex
    assert st(morph(aVL=lead(r_mv=0.5), V3=lead(s_mv=1.0)))["lvh_cornell"] == NOT  # 1.5: neither


def test_rvh():
    v1 = lead(r_mv=1.0, s_mv=0.4)
    assert st(morph(V1=v1), meas(axis=110, qrs=100))["rvh"] == MET
    assert st(morph(V1=v1), meas(axis=60, qrs=100))["rvh"] == NOT
    assert st(morph(V1=v1), meas(axis=110, qrs=130))["rvh"] == NOT
    assert st(morph(V1=lead(r_mv=0.3, s_mv=1.0)), meas(axis=110))["rvh"] == NOT
    assert st(morph(missing=("V1",)), meas(axis=110))["rvh"] == NA


def test_low_voltage():
    small = {l: lead(r_mv=0.3, s_mv=0.1) for l in C.LIMB}
    assert st(morph(**small))["low_voltage_limb"] == MET and st(morph(**small))["low_voltage_chest"] == NOT
    small_chest = {l: lead(r_mv=0.6, s_mv=0.2) for l in C.CHEST}
    assert st(morph(**small_chest))["low_voltage_chest"] == MET
    assert st(morph(missing=("aVR",), **{l: v for l, v in small.items() if l != "aVR"}))["low_voltage_limb"] == NA
    assert st(morph(missing=("aVR",)))["low_voltage_limb"] == NOT  # a big lead already disproves it


# ---------------------------------------------------------------------------------------------------- intervals
def test_pr_rules():
    assert st(ms=meas(pr=210))["first_degree_av_block"] == MET and st(ms=meas(pr=210))["short_pr"] == NOT
    assert st(ms=meas(pr=200))["first_degree_av_block"] == NOT  # > 200 ms
    assert st(ms=meas(pr=210, p=0.2))["first_degree_av_block"] == NOT  # no P waves
    assert st(ms=meas(pr=None))["first_degree_av_block"] == NA and st(ms=meas(pr=None))["short_pr"] == NA
    assert st(ms=meas(pr=110))["short_pr"] == MET


def test_long_qtc_by_sex():
    assert st(ms=meas(qtc=455), sex="m")["long_qtc"] == MET and st(ms=meas(qtc=455), sex="f")["long_qtc"] == NOT
    assert st(ms=meas(qtc=455))["long_qtc"] == NA and st(ms=meas(qtc=465))["long_qtc"] == MET
    assert st(ms=meas(qtc=440))["long_qtc"] == NOT
    assert "caveat" in rules(ms=meas(qtc=470, hr=110))["long_qtc"]["values"]


# ------------------------------------------------------------------------------------ Q waves and ST by territory
def q(ms=40, mv=0.3):
    return lead(q_mv=mv, q_ms=ms, pattern="QR")


def test_q_waves_by_territory_and_contiguity():
    s = st(morph(II=q(), aVF=q()))
    assert s["q_waves_inferior"] == MET and s["q_waves_any"] == MET and s["q_waves_lateral"] == NOT
    assert st(morph(III=q(), aVF=q()))["q_waves_inferior"] == NOT  # Q in III does not count on its own
    assert st(morph(II=q()))["q_waves_inferior"] == NOT  # one lead is not enough
    assert st(morph(II=q(ms=25), aVF=q(ms=25)))["q_waves_inferior"] == NOT  # < 30 ms
    assert st(morph(II=q(mv=0.05), aVF=q(mv=0.05)))["q_waves_inferior"] == NOT  # < 0.1 mV deep
    assert st(morph(V2=q(ms=25, mv=0.05), V3=q(ms=25, mv=0.05)))["q_waves_anterior"] == MET  # V2-V3: > 20 ms
    qs = lead(qs=True, q_mv=1.0, r_mv=0, s_mv=1.0, pattern="QS")
    assert st(morph(V1=qs, V2=qs))["q_waves_anterior"] == NOT  # V1 never counts
    assert st(morph(V2=qs, V3=qs))["q_waves_anterior"] == MET
    assert st(morph(I=q(), aVL=q()))["q_waves_lateral"] == MET and st(morph(V5=q(), V6=q()))["q_waves_lateral"] == MET
    assert st(morph(V4=q(), V5=q()))["q_waves_lateral"] == NOT  # V4-V5 belongs to neither territory here
    assert st(morph(I=q(), V6=q()))["q_waves_lateral"] == NOT  # not contiguous
    r = rules(morph(missing=("aVF",), II=q()))["q_waves_inferior"]
    assert r["status"] == NA and "aVF" in r["reason"]
    assert rules(morph(II=q(), aVF=q()))["q_waves_inferior"]["values"]["contiguous_pairs_meeting"] == [["II", "aVF"]]


def test_lbbb_makes_q_and_st_criteria_not_applicable():
    m = lbbb_morph(V2=q(ms=30), V3=q(ms=30))
    r = rules(m, meas(qrs=150))
    assert r["complete_lbbb"]["status"] == MET
    assert r["q_waves_anterior"]["status"] == NA and "left bundle branch block" in r["q_waves_anterior"]["reason"]
    assert r["q_waves_inferior"]["status"] == NOT  # nothing there to be confounded


def test_st_elevation_thresholds_by_sex_and_age():
    v = lambda x: lead(st60_mv=x, st_j_mv=x)
    m = morph(V2=v(0.22), V3=v(0.22))
    assert st(m, sex="m", age=50)["st_elevation_anterior"] == MET
    assert st(m, sex="m", age=30)["st_elevation_anterior"] == NOT  # men < 40: 0.25 mV
    assert st(m, sex="m")["st_elevation_anterior"] == NA  # age unknown: 0.20 or 0.25
    w = morph(V2=v(0.16), V3=v(0.16))
    assert st(w, sex="f")["st_elevation_anterior"] == MET and st(w, sex="m", age=60)["st_elevation_anterior"] == NOT
    assert st(w)["st_elevation_anterior"] == NA
    assert st(morph(V2=v(0.3), V3=v(0.3)))["st_elevation_anterior"] == MET  # above every threshold
    assert st(morph(II=v(0.12), III=v(0.12)))["st_elevation_inferior"] == MET  # 0.1 mV outside V2-V3
    assert st(morph(II=v(0.12)))["st_elevation_inferior"] == NOT
    assert st(morph(aVR=v(0.3), V1=v(0.05)))["st_elevation_any"] == NOT  # aVR is in no territory


def test_st_depression_shape():
    flat = lead(st_j_mv=-0.1, st60_mv=-0.1)
    down = lead(st_j_mv=-0.05, st60_mv=-0.12)
    up = lead(st_j_mv=-0.25, st60_mv=-0.06)  # upsloping: does not count
    assert st(morph(V5=flat, V6=down))["st_depression_lateral"] == MET
    assert st(morph(V5=up, V6=up))["st_depression_lateral"] == NOT
    assert st(morph(V5=lead(st_j_mv=-0.03, st60_mv=-0.03), V6=flat))["st_depression_lateral"] == NOT  # < 0.05 mV
    assert st(morph(V5=flat, V6=flat))["st_depression_any"] == MET


def test_no_morphology_means_not_measurable_not_absent():
    s = st({"ok": False, "reason": "sampled at 100 Hz"}, meas(qrs=90))
    for k in ("lvh_voltage", "q_waves_any", "st_elevation_any", "low_voltage_limb"):
        assert s[k] == NA, k
    assert s["first_degree_av_block"] == NOT and s["ivcd"] == NOT  # intervals are still read; QRS 90 ms disproves IVCD
    assert s["complete_rbbb"] == NOT  # QRS 90 ms disproves it without any lead
    assert st({"ok": False}, meas(qrs=140))["complete_rbbb"] == NA
    assert all(v == NA for v in st({"ok": False}, {"ok": False}).values())


def test_values_marked_check_are_not_used():
    m = meas(qrs=216, qtc=480)
    m["check"] = ["qrs_ms"]
    r = rules(rbbb_morph(), m)
    assert r["complete_rbbb"]["status"] == NA and "marked 'check'" in r["complete_rbbb"]["reason"]
    assert r["long_qtc"]["status"] == NA  # QT runs from the same QRS onset
    assert C.morphology(np.zeros((5000, 12)), 500, m)["ok"] is False


def test_every_rule_has_a_source_and_valid_shape():
    out = C.evaluate(morph(), meas(), "m", 50)
    assert [r["rule"] for r in out] == list(C.RULE_STATEMENTS)
    for r in out:
        assert set(r) >= {"rule", "name", "status", "values", "source", "statements"}
        assert r["status"] in (MET, NOT, NA) and r["source"]
        json.dumps(r)
    for code, names in C.STATEMENT_RULES.items():
        assert all(n in C.RULE_STATEMENTS and code in C.RULE_STATEMENTS[n] for n in names), code


# -------------------------------------------------------------------------------------------------- agreement
def test_agreement():
    assert C.agreement(MET, True) == "agree" and C.agreement(NOT, False) == "agree"
    assert C.agreement(NOT, True) == "model_only" and C.agreement(MET, False) == "rules_only"
    assert C.agreement(NA, True) == "not_measurable" and C.agreement(MET, None) is None
    assert C._model_positive({"call": "can't tell", "flagged": True, "threshold": 0.3}) is False
    assert C._model_positive({"call": None, "flagged": True, "threshold": 0.3}) is True
    assert C._model_positive({"call": None, "threshold": None}) is None


def test_statements_combine_rules_and_model():
    rs = C.evaluate(rbbb_morph(), meas(qrs=140), "m", 50)
    v = C.statement_verdicts(rs)
    assert v["CRBBB"] == MET and v["CLBBB"] == NOT
    dx = {"statements": [{"code": "CRBBB", "call": "likely", "probability": 0.9},
                         {"code": "CLBBB", "call": "likely", "probability": 0.6},
                         {"code": "IRBBB", "call": "unlikely", "probability": 0.1}]}
    s = {x["code"]: x for x in C.statements(rs, dx)}
    assert s["CRBBB"]["agreement"] == "agree" and s["CLBBB"]["agreement"] == "model_only"
    assert s["IRBBB"]["agreement"] == "agree" and s["LVH"]["agreement"] is None and s["LVH"]["model_call"] is None
    # ILMI stands for inferior or lateral Q waves
    v = C.statement_verdicts(C.evaluate(morph(I=q(), aVL=q()), meas(), "m", 50))
    assert v["ILMI"] == MET and v["LMI"] == MET and v["IMI"] == NOT


# ------------------------------------------------------------------------------------------- real ECGs, end to end
def _demo(name):
    from cardiosense_ml.io.readers import read_ecg

    h = SAMPLES / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


def _read(ecg, sex=None, age=None):
    from cardiosense_ml.delineation.measure_learned import measure_learned
    from cardiosense_ml.measure import quality

    sig, fs = C.measurement_signal(ecg)
    m = measure_learned(sig, int(fs))
    return C.read(sig, fs, m, quality(sig, int(fs)), sex=sex, age=age)


@pytest.fixture(scope="module")
def demos():
    idx = {s["name"]: s for s in json.loads((SAMPLES / "index.json").read_text())}
    names = ["ptbxl00172_crbbb", "ptbxl00598_clbbb", "ptbxl00057_norm"]
    return {n: _read(_demo(n), idx[n]["sex"], float(idx[n]["age"])) for n in names}


def test_demo_bundle_branch_blocks(demos):
    s = lambda n: {r["rule"]: r["status"] for r in demos[n]["rules"]}
    assert s("ptbxl00172_crbbb")["complete_rbbb"] == MET and s("ptbxl00172_crbbb")["complete_lbbb"] == NOT
    assert s("ptbxl00598_clbbb")["complete_lbbb"] == MET and s("ptbxl00598_clbbb")["complete_rbbb"] == NOT
    assert s("ptbxl00598_clbbb")["q_waves_anterior"] == NA  # LBBB: Q-wave criteria do not apply
    norm = s("ptbxl00057_norm")
    assert [k for k, v in norm.items() if v == MET] == [] and NA not in norm.values()
    assert demos["ptbxl00172_crbbb"]["morphology"]["qrs_boundaries"]["source"] == "learned"
    json.dumps(demos["ptbxl00172_crbbb"])  # strictly JSON-able


def test_missing_and_partly_recorded_leads_are_not_measurable():
    from dataclasses import replace

    e = _demo("ptbxl00172_crbbb")
    sig = e.signal.copy()
    sig[2500:, LEADS.index("I")] = np.nan  # only partly recorded
    sig[:2500, LEADS.index("V6")] = np.nan
    c = _read(replace(e, signal=sig), "m", 62)
    s = {r["rule"]: r for r in c["rules"]}
    assert s["complete_rbbb"]["status"] == NA
    assert "I (only partly recorded)" in s["complete_rbbb"]["reason"] and "V6 (only partly recorded)" in s["complete_rbbb"]["reason"]
    assert c["morphology"]["leads"]["V6"] is None and c["morphology"]["unusable"]["I"] == "only partly recorded"
    assert s["lvh_cornell"]["status"] != NA  # aVL and V3 are intact
    # a lead never recorded: the boundary model cannot run, the classical QRS (216 ms here) is marked "check",
    # so nothing that hangs on the QRS boundaries is read
    sig = e.signal.copy()
    sig[:, LEADS.index("V6")] = np.nan
    c = _read(replace(e, signal=sig), "m", 62)
    s = {r["rule"]: r for r in c["rules"]}
    assert not c["morphology"]["ok"] and s["complete_rbbb"]["status"] == NA


def test_low_sampling_rate_is_not_measurable():
    from dataclasses import replace

    e = _demo("ptbxl00057_norm")
    low = replace(e, signal=e.signal[::5].copy(), fs=100.0)
    c = _read(low)
    assert not c["morphology"]["ok"] and "100 Hz" in c["morphology"]["reason"]
    assert {r["rule"]: r["status"] for r in c["rules"]}["lvh_voltage"] == NA


# ------------------------------------------------------------------------------------------------- validation
def test_validation_metrics():
    from cardiosense_ml.criteria_eval import _truth, metrics

    truth = np.array([1, 1, 1, 0, 0, 0, 0, 1], bool)
    status = np.array([MET, MET, NOT, NOT, MET, NOT, NOT, NA], object)
    m = metrics(truth, status)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 3) and m["n_positive"] == 4 and m["n_measurable"] == 7
    assert m["sensitivity"] == pytest.approx(2 / 3, abs=1e-4) and m["specificity"] == 0.75 and m["ppv"] == pytest.approx(2 / 3, abs=1e-4)
    lo, hi = m["sensitivity_ci95"]
    assert 0 <= lo <= m["sensitivity"] <= hi <= 1
    import pandas as pd

    meta = pd.DataFrame({"scp_codes": [{"CRBBB": 100}, {"NORM": 100}, {}], "heart_axis": [None, "LAD", "ALAD"]})
    assert _truth(meta, ["CRBBB"]).tolist() == [True, False, False]
    assert _truth(meta, ["axis:LAD", "axis:ALAD"]).tolist() == [False, True, True]
