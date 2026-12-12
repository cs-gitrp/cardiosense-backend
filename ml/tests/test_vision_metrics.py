"""Digitisation metrics: the PhysioNet Challenge 2024 SNR reproduced exactly, and known-answer synthetic cases."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml.io.ecg import LEADS
from cardiosense_ml.vision import metrics as M
from cardiosense_ml.vision.digitisers import printed_mask

FS = 500
T = np.arange(5000) / FS
REF = 0.8 * np.sin(2 * np.pi * 1.1 * T) + 0.6 * np.exp(-((T % 0.9) - 0.45) ** 2 / 0.0004)


def _golden_inputs():
    est1 = 0.9 * np.roll(REF, 23) + 0.2 + 0.05 * np.sin(2 * np.pi * 37 * T)
    est1[:23] = np.nan
    est2 = 1.05 * np.roll(REF, -17) - 0.3 + 0.04 * np.cos(2 * np.pi * 23 * T)
    est2[-17:] = np.nan
    est2[3000:3600] = np.nan
    refm = REF.copy()
    refm[2500:] = np.nan
    return {"delayed": (REF, est1), "early_gappy": (REF, est2), "masked_early": (refm, est2)}


# Values produced by the official code (github.com/physionetchallenges/evaluation-2024: helper_code.py at 9af7dfb,
# the version that scored the 2024 Challenge, and at 1a51354, the current head) on the inputs above:
# (horizontal shift, vertical shift, SNR after evaluate_model.py's shift rule, SNR without shifting).
GOLDEN = {
    ("delayed", "2024"): (25, 0.23120049447329327, 17.215823207470354, 5.758967632369649),
    ("delayed", "head"): (25, 0.23120049447329327, 17.215823207470354, 5.758967632369649),
    ("early_gappy", "2024"): (-17, -0.30304620404554783, 20.23023850356633, 3.732665016994335),
    ("early_gappy", "head"): (-17, -0.30304620404554783, 0.0680699391052158, 3.732665016994335),
    ("masked_early", "2024"): (-17, -0.29820533227721563, 23.012978051519806, 4.273467220599219),
    ("masked_early", "head"): (-17, -0.29820533227721563, 0.13899253035739983, 4.273467220599219),
}


@pytest.mark.parametrize("case,variant", sorted(GOLDEN))
def test_matches_official_challenge_code(case, variant):
    ref, est = _golden_inputs()[case]
    hz, vt, snr, snr0 = GOLDEN[(case, variant)]
    c = M.challenge_lead(ref, est, FS, variant=variant)
    assert c["shift_samples"] == hz
    assert c["shift_mv"] == pytest.approx(vt, abs=1e-12)
    assert c["snr"] == pytest.approx(snr, abs=1e-9)
    assert M.challenge_lead(ref, est, FS, no_shift=True)["snr"] == pytest.approx(snr0, abs=1e-9)


def test_head_version_discards_early_estimates():
    """The Oct 2025 edit keeps only the first k samples of an early estimate (negative shift): a good one scores ~0 dB."""
    ref, est = _golden_inputs()["early_gappy"]
    assert M.challenge_lead(ref, est, FS, variant="2024")["snr"] > 15
    assert M.challenge_lead(ref, est, FS, variant="head")["snr"] < 0.5


def test_scale_error_known_answer():
    # est = k * ref -> noise = (k - 1) ref -> SNR = -20 log10 |k - 1|, exactly, without shifting
    for k, expect in ((1.1, 20.0), (0.5, 20 * np.log10(2)), (2.0, 0.0)):
        snr, _, _ = M.compute_snr(REF, k * REF)
        assert snr == pytest.approx(expect, abs=1e-9)


def test_white_noise_known_answer():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.05, REF.size)
    snr = M.challenge_lead(REF, REF + noise, FS, no_shift=True)["snr"]
    expect = 10 * np.log10(np.mean(REF ** 2) / np.mean(noise ** 2))
    assert snr == pytest.approx(expect, abs=1e-9)
    # alignment may move by a sample or so on noisy data but must not lose more than a fraction of a dB
    assert M.challenge_lead(REF, REF + noise, FS)["snr"] == pytest.approx(expect, abs=0.5)


def test_shift_inside_limit_is_recovered_outside_is_not():
    noisy = REF + 0.01 * np.sin(2 * np.pi * 41 * T)   # a perfect copy would score NaN (official edge case)
    late = np.concatenate([np.full(40, np.nan), noisy[:-40]])  # 80 ms late
    c = M.challenge_lead(REF, late, FS)
    assert c["shift_samples"] == 40 and c["shift_used"]        # the Challenge's sign: positive = estimate is late
    exact = 10 * np.log10(np.mean(REF[:-40] ** 2) / np.mean((REF[:-40] - noisy[:-40]) ** 2))
    assert c["snr"] == pytest.approx(exact * (REF.size - 40) / REF.size, abs=0.3)
    far = np.concatenate([np.full(400, np.nan), noisy[:-400]])  # 0.8 s late: beyond round(0.5 * fs) = 250 samples
    c = M.challenge_lead(REF, far, FS)
    assert not c["shift_used"] and c["snr"] < 3


def test_vertical_offset_limit():
    c = M.challenge_lead(REF, REF + 0.5, FS)
    assert c["shift_used"] and c["snr"] > 25
    assert M.challenge_lead(REF, REF + 0.5, FS, no_shift=True)["snr"] == pytest.approx(
        10 * np.log10(np.mean(REF ** 2) / 0.25), abs=1e-9)
    c = M.challenge_lead(REF, REF + 3.0, FS)  # more than 1 mV: the Challenge keeps the unshifted estimate
    assert not c["shift_used"]
    assert c["snr"] == pytest.approx(10 * np.log10(np.mean(REF ** 2) / 9.0), abs=1e-9)


def test_missing_segments_are_penalised_by_alpha():
    rng = np.random.default_rng(2)
    est = REF + rng.normal(0, 0.05, REF.size)
    gappy = est.copy()
    gappy[1000:2500] = np.nan  # 30% missing
    full = M.compute_snr(REF[np.isfinite(gappy)], est[np.isfinite(gappy)])[0]
    assert M.compute_snr(REF, gappy)[0] == pytest.approx(0.7 * full, abs=1e-9)


def test_edge_cases_follow_the_challenge():
    assert M.compute_snr(REF, np.full_like(REF, np.nan))[0] == 0      # nothing digitised: 0 dB
    assert np.isnan(M.compute_snr(REF, REF.copy())[0])                 # perfect copy: NaN in the official code
    c = M.challenge_lead(REF, np.full_like(REF, np.nan), FS)
    assert c["snr"] == 0 and c["shift_samples"] == 0


def _twelve(fs=500, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return np.stack([(0.5 + 0.1 * j) * np.sin(2 * np.pi * (1 + 0.05 * j) * t) + 0.3 * np.exp(-((t % 0.8) - 0.4) ** 2
                     / 0.0003) * (1 if j % 2 else -1) + rng.normal(0, 0.005, n) for j in range(12)], 1)


def test_score_uses_only_the_printed_window():
    true = _twelve()
    mask = printed_mask("3x4", 5000, FS)
    rng = np.random.default_rng(3)
    est = np.where(mask, true + rng.normal(0, 0.02, true.shape), np.nan)
    a = M.score(true, est, mask, FS, LEADS)
    garbage = est.copy()
    garbage[~mask] = 50.0  # values outside the printed window must not matter
    b = M.score(true, garbage, mask, FS, LEADS)
    assert a["snr"] == pytest.approx(b["snr"], abs=1e-9)
    assert a["recovered"] == [1.0] * 12 and a["any_output"]
    assert min(a["r"]) > 0.99 and max(a["rmse_mv"]) < 0.03
    assert len(a["snr"]) == 12 and np.isfinite(a["mean_snr"])


def test_score_recovered_fraction_and_no_output():
    true = _twelve()
    mask = printed_mask("3x4", 5000, FS)
    est = np.where(mask, true + 0.01, np.nan)
    j = LEADS.index("aVR")
    est[1250:1875, j] = np.nan  # half of aVR's printed window lost
    s = M.score(true, est, mask, FS, LEADS)
    assert s["recovered"][j] == pytest.approx(0.5)
    assert s["recovered"][LEADS.index("II")] == 1.0
    none = M.score(true, None, mask, FS, LEADS)
    assert none["mean_snr"] == 0 and none["mean_recovered"] == 0 and not none["any_output"]
    assert all(np.isnan(none["r"]))


def test_rmse_and_r_after_alignment():
    true = _twelve(n=2000)
    mask = printed_mask("6x1", 2000, FS)
    s = M.score(true, true * 1.0 + 0.4, mask, FS, LEADS)  # pure offset: removed by the vertical alignment
    assert max(s["rmse_mv"]) < 0.01 and min(s["r"]) > 0.999
    s = M.score(true, true * 1.2, mask, FS, LEADS)       # gain error: r stays 1, RMSE does not
    assert min(s["r"]) > 0.999 and min(s["rmse_mv"]) > 0.05
    noise = np.random.default_rng(4).normal(0, 0.03, true.shape)
    s = M.score(true, true + noise, mask, FS, LEADS)     # white noise: RMSE = its SD
    assert s["rmse_mv"] == pytest.approx([0.03] * 12, rel=0.1)


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        M.score(np.zeros((100, 12)), np.zeros((90, 12)), np.ones((100, 12), bool), FS, LEADS)


def test_cropped_alignment_equals_full_alignment():
    """The optional crop gives the official offsets on ordinary estimates (300 random noisy cases checked by hand)..."""
    rng = np.random.default_rng(5)
    for k in range(4):
        ref = np.full(5000, np.nan)
        ref[k * 1250:(k + 1) * 1250] = REF[k * 1250:(k + 1) * 1250]
        est = np.full(5000, np.nan)
        est[k * 1250:(k + 1) * 1250] = (np.roll(REF, int(rng.integers(-200, 200))) * 1.1 + 0.3
                                        + rng.normal(0, 0.05, 5000))[k * 1250:(k + 1) * 1250]
        a = M.align_signals(ref, est, crop=True)
        b = M.align_signals(ref, est, crop=False)
        assert a[1] == b[1] and a[2] == pytest.approx(b[2], abs=1e-12)


def test_default_alignment_is_the_official_computation_even_for_flat_estimates():
    """...but a flat estimate gives exact correlation ties that FFT round-off breaks: only the uncropped default
    reproduces the official code there. Golden values from helper_code.py (2024 version) on these inputs."""
    ref = np.full(5000, np.nan)
    ref[1250:2500] = REF[1250:2500]
    for level, vt, snr in ((0.0, -0.7949930884020159, -3.937329642316843), (0.3, -0.49933450180622485,
                                                                              -3.9685114641933694)):
        est = np.full(5000, np.nan)
        est[1250:2500] = level
        c = M.challenge_lead(ref, est, FS)
        assert c["shift_samples"] == 14 and c["shift_mv"] == pytest.approx(vt, abs=1e-12)
        assert c["snr"] == pytest.approx(snr, abs=1e-9)
        assert M.align_signals(ref, est, crop=True)[1] != 14  # the crop picks another tied peak
