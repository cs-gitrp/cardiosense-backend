"""Learned delineation: label transfer, fold discipline, decoding, the hybrid rule, LUDB parsing, the shipped model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neurokit2")

from cardiosense_ml.data.wfdb_lite import read_record  # noqa: E402
from cardiosense_ml.delineation import BOUNDARIES  # noqa: E402
from cardiosense_ml.delineation.beat import LENGTH, PRE, normalise, prepare  # noqa: E402
from cardiosense_ml.delineation.labels import align, decode_ge_median, labels_in_our_frame, parse_ge_header  # noqa: E402
from cardiosense_ml.delineation.model import decode  # noqa: E402
from cardiosense_ml.measure import measure  # noqa: E402

ML = Path(__file__).parents[1]
SAMPLES = sorted((ML / "samples").glob("*.hea"))
WEIGHTS = ML / "cardiosense_ml" / "delineation" / "weights" / "delinnet.onnx"
RESULTS = ML / "results" / "delineation"
needs_model = pytest.mark.skipif(not WEIGHTS.exists(), reason="trained model not present")


@pytest.fixture(scope="module")
def demo():
    return {p.stem: read_record(p.with_suffix(""))[0] for p in SAMPLES}


# ------------------------------------------------------------------ the median beat and the 12SL label transfer
def test_prepare_window_and_r_position(demo):
    p = prepare(demo["ptbxl00057_norm"], 500)
    assert p["ok"] and p["beat"].shape == (LENGTH, 12)
    # R sits at PRE: the beat's largest |slope| (the QRS) is within 40 ms of it
    v = np.abs(np.diff(p["beat"], axis=0)).sum(1)
    assert abs(int(v.argmax()) - PRE) <= 20
    x = normalise(p["beat"])
    assert x.shape == (12, LENGTH) and np.isclose(np.abs(x).max(), 1.0)


def test_prepare_resamples_other_rates(demo):
    from scipy.signal import resample_poly

    sig = demo["ptbxl00057_norm"]
    p500, p250 = prepare(sig, 500), prepare(resample_poly(sig, 1, 2, axis=0), 250)
    assert p250["ok"] and abs(p250["rr_s"] - p500["rr_s"]) < 0.01


def test_align_recovers_a_known_shift(demo):
    beat = prepare(demo["ptbxl00057_norm"], 500)["beat"]
    theirs = beat[40:640]  # their frame starts 40 samples later: a fiducial at s in theirs is at s + 40 in ours
    lag, corr = align(beat, theirs)
    assert lag == 40 and corr > 0.99
    shifted = np.concatenate([np.repeat(beat[:1], 25, 0), beat])[:600]  # theirs = ours delayed by 25
    lag, _ = align(beat, shifted)
    assert lag == -25


def test_ge_median_header_and_units():
    hea = "x 12 500 2\n" + "".join(f"x.dat 32 2000.0(100)/mV 32 0 0 0 0 L{j}\n" for j in range(12))
    gains, bases, n = parse_ge_header(hea)
    assert n == 2 and gains[0] == 2000.0 and bases[0] == 100.0
    raw = np.full((2, 12), 100 + 2000 * 500, "<i4")  # (raw - base) / gain = 500 (microvolts) -> 0.5 mV
    assert np.allclose(decode_ge_median(hea, raw.tobytes()), 0.5)


def test_labels_in_our_frame():
    row = {"P_On_Global": 284, "P_Off_Global": 396, "QRS_On_Global": 438, "QRS_Off_Global": 518, "T_On_Global": 634,
           "T_Off_Global": 842, "P_Found_Global": 1, "PR_Int_Global": 154}
    lab = labels_in_our_frame(row, 16)
    assert lab.tolist() == [158, 214, 235, 275, 333, 437]
    # intervals are 12SL's, whatever the lag
    assert (lab[3] - lab[2]) * 2 == 80 and (lab[5] - lab[2]) * 2 == 404 and (lab[2] - lab[0]) * 2 == 154
    assert np.isnan(labels_in_our_frame({**row, "P_Found_Global": 0}, 16)[:2]).all()
    assert np.isnan(labels_in_our_frame({**row, "PR_Int_Global": np.nan}, 16)[:2]).all()
    assert np.isnan(labels_in_our_frame(row, 500)[5])  # outside our beat: no label rather than a wrong one


def test_fold_10_is_never_labelled():
    from cardiosense_ml.delineation.dataset import ge_source

    assert ge_source(10, 21000, Path("c")) is None
    assert ge_source(9, 21000, Path("c")).replace("\\", "/").endswith("median_beats/12sl/21000/21000_medians")


def test_training_uses_folds_1_to_8_only(tmp_path, demo):
    """Train/validation split on a tiny synthetic set: fold 10 and badly aligned records never enter training."""
    from cardiosense_ml.delineation.train import run

    beats = [prepare(s, 500)["beat"] for s in list(demo.values())[:4]]
    n = 40
    ids = np.arange(1, n + 1)
    fold = np.array([(i % 10) + 1 for i in ids], np.int8)
    lab = np.tile(np.array([170, 215, 232, 275, 330, 440], np.float32), (n, 1))
    lab[fold == 10] = np.nan  # as the data job writes them
    corr = np.ones(n, np.float32)
    corr[ids == 1] = 0.5  # fold 2, badly aligned: excluded
    np.savez(tmp_path / "delin_data.npz", ecg_id=ids.astype(np.int32), fold=fold, ok=np.ones(n, bool),
             beat=np.stack([beats[i % 4] for i in range(n)]).astype(np.float16), rr_s=np.ones(n, np.float32),
             n_beats=np.ones(n, np.int16), lag=np.zeros(n, np.int16), corr=corr, scale=np.ones(n, np.float32), labels=lab)
    pd.DataFrame({"ecg_id": ids, "P_Found_Global": 1, "PR_Int_Global": 166.0, "QRS_Dur_Global": 86.0,
                  "QT_Int_Global": 416.0}).to_csv(tmp_path / "12sl_global.csv", index=False)
    r = run(tmp_path, tmp_path / "out", {"epochs": 1, "batch": 8}, threads=2)
    n_train = int(((fold <= 8) & (corr >= 0.8)).sum())
    assert r["train"].startswith(f"{n_train} records") and r["validation"].startswith(f"{int((fold == 9).sum())} records")
    assert r["fold_10"].startswith("beats loaded, never used")
    assert (tmp_path / "out" / "model" / "delinnet.pt").exists()


# ------------------------------------------------------------------ decoding and the hybrid rule
def _logits(centres: dict, width: float = 1.5) -> np.ndarray:
    t = np.arange(LENGTH)
    out = np.full((7, LENGTH), -10.0)
    for i, k in enumerate(BOUNDARIES):
        for c in np.atleast_1d(centres[k]):
            out[i] = np.maximum(out[i], 8 - 0.5 * ((t - c) / width) ** 2)
    return out


def test_decode_positions_and_uncertainty():
    d = decode(_logits({"p_on": 170.3, "qrs_on": 230, "qrs_off": 275, "t_off": 450}), 3.0)
    assert abs(d["pos"]["p_on"] - 170.3) < 0.05 and abs(d["pos"]["t_off"] - 450) < 1e-6
    assert d["spread"]["qrs_on"] < 3 and d["p_present"] > 0.9
    two = decode(_logits({"p_on": 170, "qrs_on": 230, "qrs_off": 275, "t_off": [440, 520]}), 3.0)
    assert two["spread"]["t_off"] > 30  # two candidate T ends: the model is unsure


def test_combine_hybrid_rule():
    from cardiosense_ml.delineation.measure_learned import combine, learned_intervals

    classical = {"ok": True, "heart_rate_bpm": 60.0, "rr_ms": 1000.0, "pr_ms": 150.0, "qrs_ms": 216.0, "qt_ms": 600.0,
                 "qtc_bazett_ms": 600.0, "qtc_fridericia_ms": 600.0, "qrs_axis_deg": 30.0, "beats": 10,
                 "leads_used": ["I"], "check": []}
    sure = decode(_logits({"p_on": 150, "qrs_on": 230, "qrs_off": 275, "t_off": [430, 520]}), 3.0)
    vals, unc = learned_intervals(sure)
    assert vals["qrs_ms"] == pytest.approx(90) and vals["pr_ms"] == pytest.approx(160)
    prep = {"beat": np.zeros((LENGTH, 12), np.float32)}
    h = combine(classical, prep, sure, "hybrid", {"pr_ms": 50, "qrs_ms": 50, "qt_ms": 50})
    assert h["delineation"]["source"] == {"pr_ms": "learned", "qrs_ms": "learned", "qt_ms": "classical"}
    assert h["qrs_ms"] == pytest.approx(90) and h["qt_ms"] == 600.0
    assert h["qtc_bazett_ms"] == pytest.approx(600.0)
    lrn = combine(classical, prep, sure, "learned")
    assert lrn["qt_ms"] == pytest.approx(vals["qt_ms"]) and lrn["delineation"]["source"]["qt_ms"] == "learned"
    no_p = dict(sure, p_present=0.1)
    # "no P waves" counts as the most uncertain PR: the fallback threshold decides, and 0 means always classical
    for t, want in ((0.0, "classical"), (50.0, "classical"), (None, "learned")):
        h2 = combine(classical, prep, no_p, "hybrid", {"pr_ms": t, "qrs_ms": 50, "qt_ms": 50})
        assert h2["delineation"]["source"]["pr_ms"] == want, t
        assert (h2["pr_ms"] == classical["pr_ms"]) if want == "classical" else np.isnan(h2["pr_ms"])
    assert set(classical) <= set(h)


def test_falls_back_where_not_validated(demo):
    from cardiosense_ml.delineation.measure_learned import measure_learned

    def boom(x):
        raise RuntimeError("model must not run")

    one = np.full_like(demo["ptbxl00057_norm"], np.nan)
    one[:, 0] = demo["ptbxl00057_norm"][:, 0]
    m = measure_learned(one, 500, runner=boom)
    c = measure(one, 500)
    assert m["ok"] and "all 12 leads" in m["delineation"]["reason"] and m["qrs_ms"] == c["qrs_ms"]
    broken = measure_learned(demo["ptbxl00057_norm"], 500, runner=boom)
    assert broken["ok"] and broken["delineation"]["reason"].startswith("model failed")
    assert measure_learned(np.zeros((5000, 12)), 500)["ok"] is False


def test_classical_boundaries_mirror_measure(demo):
    """classical_boundaries() must give exactly measure()'s intervals (it mirrors it for the LUDB comparison)."""
    from cardiosense_ml.delineation.measure_learned import classical_boundaries

    for name, sig in demo.items():
        m, b = measure(sig, 500), classical_boundaries(sig, 500)
        assert b["qrs_off"] - b["qrs_on"] == pytest.approx(m["qrs_ms"]), name
        if np.isfinite(m["qt_ms"]):
            assert b["t_off"] - b["qrs_on"] == pytest.approx(m["qt_ms"]), name
        else:
            assert np.isnan(b["t_off"])
        if np.isfinite(m["pr_ms"]):
            assert b["qrs_on"] - b["p_on"] == pytest.approx(m["pr_ms"]), name


# ------------------------------------------------------------------ LUDB
def test_ludb_parsing_and_reference():
    from cardiosense_ml.delineation.ludb import EXT, beat_reference, parse_waves

    waves = parse_waves([10, 20, 30, 100, 110, 130, 300, 350, 400], ["(", "p", ")", "(", "N", ")", "(", "t", ")"])
    assert waves[0] == ("p", 10, 20, 30) and waves[1] == ("N", 100, 110, 130)
    assert np.isnan(parse_waves([5, 20], ["N", ")"])[0][1])  # a missing onset is NaN
    per_lead = {e: [("p", 10 + j, 20, 30), ("N", 100 + j, 110, 130 + j), ("t", 300, 350, 400 + 2 * j)]
                for j, e in enumerate(EXT)}
    ref = beat_reference(per_lead, 110)
    assert ref["qrs_on"] == 100 and ref["qrs_off"] == 141 and ref["p_on"] == 10 and ref["t_off"] == 422
    assert ref["qrs_on_med"] == 105.5


def test_ludb_units_from_raw(tmp_path):
    """LUDB 1.0.1 headers rescale each lead to 1 mV peak to peak; we read (raw - baseline) / 1000 instead."""
    from cardiosense_ml.delineation.ludb import EXT, read_signal

    raw = (np.arange(24, dtype="<i2").reshape(2, 12) * 100)
    raw.tofile(tmp_path / "1.dat")
    (tmp_path / "1.hea").write_text("1 12 500 2\n" + "".join(f"1.dat 16 1716(6)/mV 0 0 0 0 0 {e}\n" for e in EXT))
    assert np.allclose(read_signal(tmp_path / "1"), (raw - 6) / 1000.0)


# ------------------------------------------------------------------ the shipped model
@needs_model
def test_shipped_model_on_the_two_demo_failures(demo):
    """The two demo ECGs the classical method mis-measured come out in a physiological range."""
    from cardiosense_ml.delineation.measure_learned import measure_learned

    crbbb = measure_learned(demo["ptbxl00172_crbbb"], 500, "learned")
    assert 120 <= crbbb["qrs_ms"] <= 200 and crbbb["check"] == []
    ami = measure_learned(demo["ptbxl01014_ami"], 500, "learned")
    assert 70 <= ami["qrs_ms"] <= 120 and 300 <= ami["qt_ms"] <= 450


@needs_model
def test_shipped_model_outputs_same_keys_on_every_demo(demo):
    from cardiosense_ml.delineation.measure_learned import measure_learned

    for name, sig in demo.items():
        c, m = measure(sig, 500), measure_learned(sig, 500)
        assert set(c) <= set(m) and m["ok"], name
        assert m["delineation"]["mode"] == "hybrid" and "reason" not in m["delineation"], name


@needs_model
def test_hybrid_thresholds_are_the_ones_chosen_on_fold_9():
    from cardiosense_ml.delineation.measure_learned import model_card

    rep = RESULTS / "delineation_vs_12sl.json"
    if not rep.exists():
        pytest.skip("fold 9/10 evaluation not produced yet (kaggle/job_delin_eval.py)")
    chosen = json.loads(rep.read_text())["hybrid_thresholds_ms"]
    shipped = model_card()["hybrid_thresholds_ms"]
    assert shipped == chosen and set(chosen) == {"pr_ms", "qrs_ms", "qt_ms"}


@needs_model
def test_onnx_matches_pytorch(demo):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from cardiosense_ml.delineation.export import check_parity

    pt = RESULTS / "model" / "delinnet.pt"
    X = np.stack([normalise(prepare(s, 500)["beat"]) for s in demo.values()])
    r = check_parity(WEIGHTS, pt, X)
    assert r["max_abs_output_diff"] < 1e-4 and r["max_abs_position_diff_samples"] < 1e-3


def test_paired_comparison_uses_the_same_records():
    import pandas as pd

    from cardiosense_ml.delineation.evaluate import errors, paired

    ref = pd.DataFrame({"QT_Int_Global": [400.0] * 10})
    classical = pd.DataFrame({"qt_ms": [400.0] * 7 + [np.nan] * 3})       # skips the 3 hard records
    learned = pd.DataFrame({"qt_ms": [400.0] * 7 + [460.0] * 3})          # attempts them, misses by 60 ms
    e_c = errors(classical, ref, {"qt_ms": "QT_Int_Global"}, ("qt_ms",))["qt_ms"]
    assert e_c["within_tolerance"] == 1.0 and e_c["within_tolerance_all"] == pytest.approx(0.7)  # the trap, and its fix
    p = paired({"classical": classical, "learned": learned}, ref, {"qt_ms": "QT_Int_Global"}, ("qt_ms",), boot=200)
    assert p["qt_ms"]["n_common"] == 7 and p["qt_ms"]["classical"]["within_tolerance"] == 1.0
    assert p["qt_ms"]["learned"]["within_tolerance"] == 1.0  # same records, same answer
    assert "learned_minus_classical" in p["qt_ms"]["paired_differences"]
