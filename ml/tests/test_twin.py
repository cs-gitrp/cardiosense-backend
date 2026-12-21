"""Normal twin: the shared frame, which differences are pointed at, and the search (twin/)."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardiosense_ml import criteria
from cardiosense_ml.delineation.measure_learned import measure_learned
from cardiosense_ml.evidence.extract import ptbxl_ecg
from cardiosense_ml.measure import LEADS, quality
from cardiosense_ml.twin import beat as B
from cardiosense_ml.twin import build as T
from cardiosense_ml.twin import compare as C
from cardiosense_ml.twin import library as Lb
from cardiosense_ml.twin import serve
from cardiosense_ml.twin.reading import no_p_rhythm, p_comparable, reads_normal

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def _describe(name):
    sig, fs = criteria.measurement_signal(ptbxl_ecg(SAMPLES / name))
    m, q = measure_learned(sig, int(fs)), quality(sig, int(fs))
    return B.describe(sig, fs, m, q), m, q, sig


@pytest.fixture(scope="module")
def norm():
    return _describe("ptbxl00057_norm")


@pytest.fixture(scope="module")
def clbbb():
    return _describe("ptbxl00598_clbbb")


def person(ecg_id=1, hr=70.0, axis=40.0, pr=160.0, qrs=90.0, qtc=410.0, age=50.0, sex=0, **amps):
    """A made-up beat description: flat leads, the given numbers."""
    a = {k: [0.1] * 12 for k in B.AMPS}
    for k, v in amps.items():
        a[k] = [v] * 12 if np.isscalar(v) else list(v)
    wave = np.zeros((B.LENGTH, 12)) + ecg_id * 0.05
    return {"ok": True, "wave": wave, "amps": a, "n_beats": 8, "unusable": {}, "ecg_id": ecg_id, "age": age, "sex": sex,
            "intervals": {"heart_rate_bpm": hr, "pr_ms": pr, "qrs_ms": qrs, "qt_ms": 400.0, "qtc_ms": qtc, "axis_deg": axis},
            "bounds_ms": {"p_on": None if pr is None else -pr, "qrs_on": 0.0, "qrs_off": qrs, "t_off": 400.0}}


def library(people, z=None, max_distance=math.inf):
    ids = np.array([p["ecg_id"] for p in people])
    z = np.zeros((len(people), 2), np.float32) if z is None else np.asarray(z, np.float32)
    return Lb.Library.from_arrays(Lb.rows_to_arrays(people), ids, z, {}, max_distance)


# ---------------------------------------------------------------------------------------------------- the beat
def test_the_beat_uses_the_readings_own_numbers(norm):
    d, m, q, sig = norm
    c = criteria.read(sig, 500.0, m, q)["morphology"]
    assert d["intervals"]["qrs_ms"] == m["qrs_ms"] and d["intervals"]["pr_ms"] == m["pr_ms"]
    assert d["intervals"]["qtc_ms"] == m["qtc_fridericia_ms"]
    for j, lead in enumerate(LEADS):
        assert d["amps"]["st60_mv"][j] == c["leads"][lead]["st60_mv"]
        assert d["amps"]["r_mv"][j] == c["leads"][lead]["r_max_mv"]


def test_time_zero_is_qrs_onset_and_the_baseline_is_the_pr_segment(norm, clbbb):
    for d, *_ in (norm, clbbb):
        w = d["wave"]
        assert w.shape == (B.LENGTH, 12) == (280, 12)
        pr_segment = w[B.N_PRE - 5:B.N_PRE - 1]
        assert np.abs(pr_segment.mean(axis=0)).max() < 0.02
        off = B.N_PRE + int(d["bounds_ms"]["qrs_off"] / 4)
        steepest = int(np.argmax(np.abs(np.diff(w[:B.N_PRE + 60], axis=0)).sum(axis=1)))
        assert B.N_PRE <= steepest < off  # the QRS lies inside its bounds


def test_to_frame_keeps_the_shape_and_holds_short_ends():
    t = np.arange(640) / 500.0
    beat = np.tile(np.sin(2 * np.pi * 5 * t)[:, None], (1, 12))
    w = B.to_frame(beat, 220)[:, 0]
    want = np.sin(2 * np.pi * 5 * (220 / 500.0 + (np.arange(B.LENGTH) - B.N_PRE) / 250.0))
    assert np.abs(w[15:-15] - want[15:-15]).max() < 0.01  # time 0 (sample N_PRE) is the QRS onset given
    assert np.isfinite(B.to_frame(beat, 150)).all()  # a QRS onset 200 ms before R: the window starts before the beat


def test_a_value_marked_check_is_not_compared(norm):
    _, m, _, _ = norm
    iv = B.intervals({**m, "check": ["pr_ms", "qtc_bazett_ms"]})
    assert iv["pr_ms"] is None and iv["qt_ms"] is None and iv["qtc_ms"] is None and iv["qrs_ms"] == m["qrs_ms"]


def test_a_flat_lead_is_left_out():
    sig, fs = criteria.measurement_signal(ptbxl_ecg(SAMPLES / "ptbxl00057_norm"))
    sig = sig.copy()
    sig[:, 8] = 0.0
    d = B.describe(sig, fs, measure_learned(sig, 500), quality(sig, 500))
    assert "V3" in d["unusable"] and all(d["amps"][k][8] is None for k in B.AMPS)
    diffs = C.raw_differences(d, person())
    assert not any(lead == "V3" for dd in diffs.values() for _, lead in dd)


# --------------------------------------------------------------------------------------------- what is pointed at
def _cal(rng):
    """Normal pairs: small random differences."""
    pairs = []
    for _ in range(400):
        a = person(pr=160 + rng.normal(0, 15), qrs=90 + rng.normal(0, 6), qtc=410 + rng.normal(0, 12),
                   **{k: 0.5 + rng.normal(0, 0.1, 12) for k in B.AMPS})
        pairs.append(C.raw_differences(a, person(**{k: 0.5 for k in B.AMPS})))
    return C.calibrate(pairs), pairs


def test_calibration_highlights_about_one_normal_in_twenty():
    cal, pairs = _cal(np.random.default_rng(0))
    _, fresh = _cal(np.random.default_rng(1))
    for group in (pairs, fresh):
        hit = [any(max(rr.values()) > cal["segment_max"][s] for s, rr in C.ratios(p, cal["usual"]).items() if rr)
               for p in group]
        assert 0.01 < np.mean(hit) < 0.10


def test_a_wide_qrs_is_the_highlight_in_words_and_numbers():
    cal, _ = _cal(np.random.default_rng(0))
    r = C.compare(person(qrs=138.0, **{k: 0.5 for k in B.AMPS}), person(qrs=98.0, **{k: 0.5 for k in B.AMPS}), cal)
    assert [s["id"] for s in r["segments"] if s["notable"]] == ["QRS"]
    top = r["differences"][0]
    assert (top["feature"], top["diff"], top["notable"]) == ("qrs_ms", 40.0, True) and top["usual"] < 40
    assert top["text"] == "Your QRS is 40 ms wider here (138 ms, theirs 98 ms)."
    assert {"pr_ms", "qrs_ms", "qtc_ms"} <= {d["feature"] for d in r["differences"]}  # intervals are always listed


def test_a_qs_complex_is_not_called_a_q_wave():
    cal, _ = _cal(np.random.default_rng(0))
    r_mv, q_mv = [0.5] * 12, [0.5] * 12
    r_mv[8], q_mv[8] = 0.0, 2.1  # V3 points only downward, as in left bundle branch block
    qs, other = person(**{k: 0.5 for k in B.AMPS} | {"r_mv": r_mv, "q_mv": q_mv}), person(**{k: 0.5 for k in B.AMPS})
    row = next(d for d in C.compare(qs, other, cal)["differences"] if d["feature"] == "q_mv")
    assert row["text"] == "Your QRS in V3 points only downward (2.10 mV deep), theirs does not." and row["notable"]
    assert (row["name"], row["only_downward"]) == ("QS complex", "you")
    row = next(d for d in C.compare(other, qs, cal)["differences"] if d["feature"] == "q_mv")
    assert row["text"].startswith("Their QRS in V3 points only downward") and row["only_downward"] == "twin"
    assert C._sentence("st60_mv", "V6", -0.10, -0.001).endswith("theirs 0.00 mV).")


def test_an_inverted_t_wave_names_its_leads():
    cal, _ = _cal(np.random.default_rng(0))
    t = [0.5] * 12
    t[9] = t[10] = -0.6  # V4, V5
    r = C.compare(person(**{k: 0.5 for k in B.AMPS} | {"t_mv": t}), person(**{k: 0.5 for k in B.AMPS}), cal)
    seg = {s["id"]: s for s in r["segments"]}
    assert seg["T"]["notable"] and set(seg["T"]["leads"]) == {"V4", "V5"} and not seg["QRS"]["notable"]
    assert "points down, theirs points up" in r["differences"][0]["text"]


def test_no_p_comparison_and_nothing_notable_for_a_normal_reading():
    cal, _ = _cal(np.random.default_rng(0))
    a, b = person(pr=300.0, qrs=150.0), person()
    r = C.compare(a, b, cal, p_ok=False)
    assert not r["segments"][0]["compared"] and all(d["segment"] != "P" for d in r["differences"])
    r = C.compare(a, b, cal, notable_allowed=False)
    assert not any(s["notable"] for s in r["segments"]) and not any(d["notable"] for d in r["differences"])


def test_identical_beats_say_the_same():
    cal, _ = _cal(np.random.default_rng(0))
    r = C.compare(person(), person(), cal)
    assert not any(s["notable"] for s in r["segments"])
    assert all("the same length" in d["text"] for d in r["differences"])


# ---------------------------------------------------------------------------------------------------- the search
def crowd(n=12, start=1, **kw):
    return [person(ecg_id=start + i, **kw) for i in range(n)]


def test_waves_survive_packing():
    w = np.random.default_rng(0).normal(0, 1, (3, B.LENGTH, 12))
    assert np.abs(Lb.unpack(Lb.pack(w)) - w).max() <= Lb.WAVE_STEP_MV / 2 + 1e-6


def test_the_nearest_of_the_right_rate_axis_sex_and_age_wins():
    people = crowd(12) + crowd(12, 101, hr=95.0) + crowd(12, 201, axis=-25.0) + crowd(12, 301, sex=1)
    z = np.full((48, 2), 5.0)
    z[7] = 3.0  # the nearest allowed one
    z[12:] = 0.1  # the others are nearer but differ in rate, axis or sex
    lib = library(people, z)
    t = lib.find(np.zeros(2), 70.0, 40.0, "m", 50.0)
    assert lib.person(t["row"])["ecg_id"] == 8 and t["tier"] == "close" and t["relaxed"] == []
    assert t["n_candidates"] == 12 and t["distance"] == pytest.approx(3 * 2 ** 0.5)


def test_age_is_given_up_before_sex_and_both_are_said():
    lib = library(crowd(12, age=80.0) + crowd(12, 101, sex=1, age=30.0))
    assert lib.find(np.zeros(2), 70.0, 40.0, "m", 30.0)["relaxed"] == ["age"]
    lib = library(crowd(3) + crowd(12, 101, sex=1))
    t = lib.find(np.zeros(2), 70.0, 40.0, "m", 50.0)
    assert (t["tier"], t["relaxed"]) == ("any_age_or_sex", ["age", "sex"])
    t = lib.find(np.zeros(2), 70.0, 40.0, None, None)  # unknown: nothing was given up
    assert t["relaxed"] == [] and t["n_candidates"] == 15
    t = lib.find(np.zeros(2), 83.0, 40.0)
    assert (t["tier"], t["relaxed"]) == ("wider", ["rate_and_axis"])


def test_an_abnormal_axis_is_matched_to_the_nearest_normal_one():
    assert Lb.clamp_axis(40.0) == 40.0 and Lb.clamp_axis(-61.0) == -30.0 and Lb.clamp_axis(130.0) == 90.0
    assert Lb.clamp_axis(-100.0) == -30.0 and Lb.clamp_axis(170.0) == 90.0 and Lb.clamp_axis(-179.0) == 90.0
    lib = library(crowd(12, axis=-28.0) + crowd(12, 101, axis=60.0))
    assert lib.person(lib.find(np.zeros(2), 70.0, -86.0)["row"])["ecg_id"] < 100


def test_no_match_says_why():
    lib = library(crowd(12), np.ones((12, 2)), max_distance=1.0)
    for args, code in ((([0, 0], 70.0, 40.0), "no_close_match"), (([1, 1], 140.0, 40.0), "no_close_rate"),
                       (([1, 1], 70.0, -80.0), "no_close_axis")):
        with pytest.raises(Lb.NoMatch) as e:
            lib.find(np.array(args[0], float), *args[1:])
        assert e.value.code == code and e.value.text.endswith((".", "mislead."))


def test_an_ecg_from_the_library_is_not_its_own_twin():
    people = crowd(12)
    z = np.arange(24).reshape(12, 2)
    lib = library(people, z)
    assert lib.person(lib.find(z[3], 70.0, 40.0)["row"])["ecg_id"] == 4
    assert lib.person(lib.find(z[3], 70.0, 40.0, wave=people[3]["wave"])["row"])["ecg_id"] != 4


# ---------------------------------------------------------------------------------------------- reading the reading
def _dx(status="ok", **calls):
    return {"status": status, "statements": [{"code": c, "call": v, "flagged": v in ("likely", "flagged")}
                                             for c, v in calls.items()]}


def test_reads_normal():
    assert reads_normal(_dx(NORM="flagged", SR="likely", LVH="unlikely"))
    assert reads_normal(_dx(NORM="likely"), [{"code": "BRADY"}])
    assert not reads_normal(_dx(NORM="likely"), [{"code": "1AVB"}])
    assert not reads_normal(_dx(NORM="flagged", LVH="likely"))
    assert not reads_normal(_dx(NORM="can't tell"))
    assert not reads_normal(_dx("refused", NORM="likely")) and not reads_normal(None)


def test_p_waves_are_compared_only_where_there_are_some():
    assert p_comparable(160.0, 0.99, _dx(SR="likely"))
    assert not p_comparable(None, 0.99, _dx()) and not p_comparable(float("nan"), 0.9, None)
    assert not p_comparable(160.0, 0.2, _dx())
    for code in ("AFIB", "AFLT", "PACE", "3AVB"):
        assert not p_comparable(160.0, 0.99, _dx(**{code: "likely"})) and no_p_rhythm(_dx(**{code: "flagged"})) == code


# ------------------------------------------------------------------------------------------------ building it
def test_label_rule():
    codes = [{"NORM": 100.0, "SR": 0.0}, {"NORM": 80.0, "SR": 0.0}, {"NORM": 100.0, "NDT": 100.0}, {"NORM": 100.0},
             {"NORM": 100.0, "SR": 0.0}, {"NORM": 100.0, "SBRAD": 0.0}]
    meta = pd.DataFrame({"scp_codes": codes, "extra_beats": [None, None, None, None, "VES1", None],
                         "pacemaker": [None] * 6})
    assert T.label_rule(meta).tolist() == [True, False, False, True, False, True]


def test_groups_and_wilson_interval():
    assert T.groups_of({"CRBBB", "INVT"}) == ["BBB"] and T.groups_of({"LVH", "1AVB", "STD_"}) == ["1AVB", "LVH"]
    assert T.groups_of({"INVT", "SR"}) == ["STTC"] and T.groups_of({"AFIB"}) == []
    s = T.share(80, 100)
    assert s["share"] == 0.8 and s["ci95"] == [0.7112, 0.8666]  # Wilson, as published in standard tables
    assert T.share(0, 0)["share"] is None


def test_segment_report_counts_target_hits():
    row = lambda codes, notable, scores, normal=False: {
        "found": True, "codes": codes, "notable": notable, "scores": scores, "p_ok": True, "reads_normal": normal}
    res = [row({"CLBBB"}, ["QRS", "T"], {"P": 0.1, "QRS": 3.0, "ST": 0.5, "T": 2.0}),
           row({"CRBBB"}, [], {"P": None, "QRS": 0.8, "ST": 0.5, "T": 0.2}),
           row({"INVT"}, ["T"], {"P": 0.1, "QRS": 0.2, "ST": 0.5, "T": 2.0}, normal=True)]
    r = T.segment_report(res)
    assert r["BBB"]["share"] == 0.5 and not r["BBB"]["passes"] and r["BBB"]["target_has_top_score_alone"]["k"] == 1
    assert r["STTC"]["passes"] and not T.segment_report(res, end_to_end=True)["STTC"]["passes"]
    assert r["1AVB"]["share"] is None and not r["1AVB"]["passes"]


def test_extraction_end_to_end_on_the_demo_records(tmp_path):
    """extract() reads records as the job does; the stored arrays come back as the same person."""
    names = [s["name"] for s in json.loads((SAMPLES / "index.json").read_text())][:3]
    rows = [T.describe_record((int(n[5:10]), str(SAMPLES / n), "m", 60.0)) for n in names]
    assert all(r["ok"] and r["verdict"] == "good" for r in rows)
    a = Lb.rows_to_arrays([{**r["d"], "ecg_id": r["ecg_id"], "age": 60.0, "sex": 0} for r in rows])
    np.savez_compressed(tmp_path / "x.npz", **a)
    back = Lb.Library.from_arrays(dict(np.load(tmp_path / "x.npz")), a["ecg_id"], np.zeros((3, 2))).person(2)
    want = rows[2]["d"]
    assert back["intervals"]["qrs_ms"] == pytest.approx(want["intervals"]["qrs_ms"], abs=1e-3)
    assert np.abs(back["wave"] - want["wave"]).max() < 0.0011 and back["sex"] == "m"
    bad = T.describe_record((1, str(tmp_path / "missing"), None, None))
    assert not bad["ok"] and "FileNotFound" in bad["reason"]


def test_finish_adds_the_results_and_changes_no_beat(tmp_path):
    people = crowd(3)
    np.savez_compressed(tmp_path / Lb.LIBRARY_FILE, **Lb.rows_to_arrays(people))
    (tmp_path / Lb.CARD_FILE).write_text(json.dumps({"library": {"n": 3}, "calibration": {"max_distance": 1}}))
    r = {"k": 1, "n": 2, "share": 0.5, "ci95": [0.1, 0.9], "passes": False, "different_twins": 2}
    results = {"fold": 10, "V2_twin_reads_normal": r, "V4_segment": {g: r for g in T.GROUPS}, "reported": {}}
    card = T.finish(tmp_path, results, {"1": {"reads_normal": True}, "2": {"reads_normal": False}, "3": {"reads_normal": True}})
    lib = Lb.Library(tmp_path, np.array([1, 2, 3]), np.zeros((3, 2)))  # its SHA-256 matches the new card
    assert [lib.person(i)["model_reads_normal"] for i in range(3)] == [True, False, True]
    want = Lb.rows_to_arrays(people)
    assert all(np.array_equal(lib.a[k], want[k], equal_nan=k != "ecg_id") for k in want)
    assert card["calibration"] == {"max_distance": 1} and card["validation"]["people"] == 2
    said = serve.limits(card)
    assert said.count("50 of 100") == 4 and "does not mean nothing is there" in said and serve.limits({}) is None
