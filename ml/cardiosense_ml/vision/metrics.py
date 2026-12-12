"""Signal-level metrics for ECG digitisation, with the PhysioNet Challenge 2024 SNR reproduced exactly.

Reference implementation: George B. Moody PhysioNet Challenge 2024 scoring code,
https://github.com/physionetchallenges/evaluation-2024 (BSD-2), `helper_code.py` (`align_signals`, `compute_snr`) and
`evaluate_model.py` (per-channel loop). Reyna et al., "Digitization and classification of ECG images: the George B.
Moody PhysioNet Challenge 2024", Computing in Cardiology 2024.

What the Challenge does, per record and per lead (and what this module repeats):

1. A missing digitised record becomes all-NaN.
2. `align_signals` (Sameni, Koscova, Reyna, July 2024): both signals are quantised to 256 amplitude levels between their
   joint min and max, drawn as binary 2-D images, smoothed (Gaussian, sigma 0.5), and cross-correlated (FFT); the
   correlation peak, compared with the reference's auto-correlation peak, gives a horizontal shift (samples) and a
   vertical shift (mV). The shifted signal is used only if |horizontal| <= round(0.5 * fs) samples and
   |vertical| <= 1.0 mV; otherwise the unshifted one is.
3. `compute_snr` with `keep_nans=True`: over samples finite in both signals, SNR = 10 log10(mean(ref^2) /
   mean((ref - est)^2)), then multiplied by alpha = (samples finite in both) / (samples finite in the reference), so
   missing output is penalised. No overlap at all gives 0 dB. The Challenge score is the mean over all (record, lead)
   pairs (`np.nanmean`).

Version note: the scoring code of the 2024 Challenge (helper_code.py as of 733b003, 21 Aug 2024; unchanged at 9af7dfb,
13 Sep 2024) shifts an early estimate (negative offset) later by prepending NaNs to the whole estimate. A later edit ("Clarify shift", 1a51354, 17 Oct 2025) changed that line to
`concatenate((nan * ones(k), x_est[:-offset_hz]))`, which for a negative offset keeps only the first k samples (k = the
shift), not the first n - k: an estimate that needs shifting right is then mostly discarded and scores near 0 dB.
`variant="2024"` (default) reproduces the scored version; `variant="head"` reproduces the current repository code,
bug included, so its effect can be measured.

Printed window: on a paper ECG each lead is printed only for part of the recording (GE 3x4: 2.5 s per lead plus a
10 s lead II strip). The reference is set to NaN outside the printed window before scoring, so samples a digitiser
could never see neither count as signal nor as missing output (the Challenge's own references are masked the same
way: ecg-image-kit `--mask_unplotted_samples`). Our choice, which departs from the Challenge (it masks only the
reference): the estimate is cut to the same window, because the Challenge's alignment sets its amplitude quantisation
from the estimate's min and max, so values a tool writes outside the printed window (for example a lead it fills from
a rhythm row) would otherwise change the score, and could be shifted into the window. For the Oxford adapter and for
Open-ECG-Digitizer's 3x4 and 6x1 outputs the estimate is already NaN outside the window, so the cut changes nothing.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

NUM_QUANT_LEVELS = 2 ** 8
MAX_HZ_SHIFT_S = 0.5     # evaluate_model.py: max_hz_shift = np.round(0.5 * sampling_frequency)
MAX_VT_SHIFT_MV = 1.0    # evaluate_model.py: max_vt_shift = 1.0


# ---------------------------------------------------------------------------------- Challenge code, ported verbatim

def _convert_signal(x, num_quant_levels, min_amp, max_amp, max_t):
    idx = np.isfinite(x)
    t = np.arange(1, np.size(x) + 1)[idx]
    y = x[idx]
    y = np.round((num_quant_levels - 1) * (y - min_amp) / (max_amp - min_amp) + 1).astype(int)
    y = np.clip(y, 1, num_quant_levels)
    A = np.zeros((num_quant_levels, max_t))
    A[y - 1, t - 1] = 1
    return A


def _fft_correlate(A_ref, A_est):
    return fftconvolve(A_ref, np.flip(np.flip(A_est, axis=0), axis=1), mode="full")


def _offsets(x_ref, x_est, num_quant_levels: int = NUM_QUANT_LEVELS, smooth: bool = True, sigma: float = 0.5,
             crop: bool = False) -> tuple[int, float]:
    """The offset estimate of helper_code.align_signals: (horizontal [samples], vertical [mV]).

    crop=True (not the default) works on the columns where either signal has a sample, plus a margin wider than the
    Gaussian kernel: the cross-correlation values are mathematically the same at every lag and it is 4x faster for a
    2.5 s lead, but where the correlation has exact ties (a flat, constant estimate) the peak is decided by FFT
    round-off, which depends on the FFT size, so the chosen offset can differ from the official code's. The default
    (crop=False) is the official computation.
    """
    min_amp = min(np.nanmin(x_ref), np.nanmin(x_est))
    max_amp = max(np.nanmax(x_ref), np.nanmax(x_est))
    max_t = max(np.size(x_ref), np.size(x_est))
    if crop:
        pad = lambda x: np.concatenate([x, np.full(max_t - x.size, np.nan)])  # noqa: E731 - NaN = empty column
        x_ref, x_est = pad(x_ref), pad(x_est)
        cols = np.flatnonzero(np.isfinite(x_ref) | np.isfinite(x_est))
        a, b = max(0, cols[0] - 8), min(max_t, cols[-1] + 9)
        x_ref, x_est, max_t = x_ref[a:b], x_est[a:b], b - a
    A_ref = _convert_signal(x_ref, num_quant_levels, min_amp, max_amp, max_t)
    A_est = _convert_signal(x_est, num_quant_levels, min_amp, max_amp, max_t)
    if smooth:
        A_ref = gaussian_filter(A_ref, sigma)
        A_est = gaussian_filter(A_est, sigma)
    A_cross = _fft_correlate(A_ref, A_est)
    idx_cross = np.unravel_index(np.argmax(A_cross), A_cross.shape)
    A_auto = _fft_correlate(A_ref, A_ref)
    idx_auto = np.unravel_index(np.argmax(A_auto), A_auto.shape)
    offset_hz = int(idx_auto[1] - idx_cross[1])
    offset_vt = (idx_auto[0] - idx_cross[0]) / (num_quant_levels - 1) * (max_amp - min_amp)
    return offset_hz, float(offset_vt)


def _shift(x_est, offset_hz: int, offset_vt: float, variant: str = "2024"):
    if offset_hz < 0:
        if variant == "head":   # current repository code (Oct 2025 edit), kept to measure its effect
            x_est_shifted = np.concatenate((np.nan * np.ones(-offset_hz), x_est[:-offset_hz]))
        else:                   # the version that scored the 2024 Challenge
            x_est_shifted = np.concatenate((np.nan * np.ones(-offset_hz), x_est))
    else:
        x_est_shifted = np.concatenate((x_est[offset_hz:], np.nan * np.ones(offset_hz)))
    return x_est_shifted - offset_vt


def align_signals(x_ref, x_est, num_quant_levels: int = NUM_QUANT_LEVELS, smooth: bool = True, sigma: float = 0.5,
                  variant: str = "2024", crop: bool = False):
    """Port of helper_code.align_signals. Returns (shifted estimate, horizontal offset [samples], vertical [mV])."""
    x_ref = np.asarray(x_ref, dtype=np.float64)
    x_est = np.asarray(x_est, dtype=np.float64)
    if np.any(np.isfinite(x_ref)) and np.any(np.isfinite(x_est)):
        hz, vt = _offsets(x_ref, x_est, num_quant_levels, smooth, sigma, crop)
        return _shift(x_est, hz, vt, variant), hz, vt
    return x_est.copy(), 0, 0.0


def compute_snr(x_ref, x_est, keep_nans: bool = True, signal_median: bool = False, noise_median: bool = False):
    """Port of helper_code.compute_snr. Returns (snr dB, signal power, noise power)."""
    x_ref = np.asarray(x_ref, dtype=np.float64).copy()
    x_est = np.asarray(x_est, dtype=np.float64).copy()
    assert x_ref.ndim == x_est.ndim == 1
    n_ref, n_est = np.size(x_ref), np.size(x_est)
    if n_est < n_ref:
        x_est = np.concatenate((x_est, np.nan * np.ones(n_ref - n_est)))
    elif n_est > n_ref:
        x_ref = np.concatenate((x_ref, np.nan * np.ones(n_est - n_ref)))
    idx_ref = np.isfinite(x_ref)
    idx_est = np.isfinite(x_est)
    if keep_nans:
        idx = np.logical_and(idx_ref, idx_est)
    else:
        x_est[~idx_est] = 0
        idx = idx_ref
    x_ref = x_ref[idx]
    x_est = x_est[idx]
    x_noise = x_ref - x_est
    if np.any(np.isfinite(x_ref)):
        p_signal = np.nanmean(x_ref ** 2) if not signal_median else np.nanmedian(x_ref ** 2)
    else:
        p_signal = float("nan")
    if np.any(np.isfinite(x_noise)):
        p_noise = np.nanmean(x_noise ** 2) if not noise_median else np.nanmedian(x_noise ** 2)
    else:
        p_noise = float("nan")
    if p_signal > 0 and p_noise > 0:
        snr = 10 * np.log10(p_signal / p_noise)
    elif np.sum(idx) == 0 and np.sum(idx_ref) > 0:
        snr = 0
    else:
        snr = float("nan")
    if keep_nans:
        alpha = np.sum(idx) / np.sum(idx_ref)
        snr *= alpha
    return float(snr), float(p_signal), float(p_noise)


def challenge_lead(ref, est, fs: float, no_shift: bool = False, variant: str = "2024", crop: bool = False) -> dict:
    """One lead exactly as evaluate_model.py scores it. `ref`/`est` are 1-D mV arrays (NaN = no value).

    Also returns `snr_head` (the same offsets applied with the current repository's shift code) and the shifted
    estimate (`aligned`, of the requested variant).
    """
    ref = np.asarray(ref, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    max_hz_shift = np.round(MAX_HZ_SHIFT_S * fs)
    hz, vt, used = 0, 0.0, False
    shifted = {"2024": est, "head": est}
    if not no_shift and np.any(np.isfinite(ref)) and np.any(np.isfinite(est)):
        hz, vt = _offsets(ref, est, crop=crop)
        if abs(hz) <= max_hz_shift and abs(vt) <= MAX_VT_SHIFT_MV:
            shifted = {v: _shift(est, hz, vt, v) for v in shifted}
            used = True
    snr = {v: compute_snr(ref, x)[0] for v, x in shifted.items()}
    return {"snr": snr[variant], "snr_head": snr["head"], "shift_samples": int(hz), "shift_mv": float(vt),
            "shift_used": used, "aligned": shifted[variant]}


# ---------------------------------------------------------------------------------- per-image metrics

def _pearson(a, b) -> float:
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def score(true: np.ndarray, est: np.ndarray | None, mask: np.ndarray, fs: float, leads: tuple[str, ...]) -> dict:
    """Score one digitised ECG against the true signal over the printed window.

    true, est: [n, L] mV (est None = the digitiser produced nothing). mask: [n, L] bool, True where the lead was
    printed. Returns per-lead lists (same order as `leads`) and image-level means:

    - snr: Challenge 2024 SNR (dB), reference restricted to the printed window, scored version (`variant="2024"`).
    - snr_head: the same with the current repository's align_signals (see the module note).
    - snr_noshift: Challenge SNR with alignment switched off (`evaluate_model.py -n`).
    - r, rmse_mv: Pearson r and RMSE (mV) after the Challenge alignment (horizontal shift and vertical offset, when
      within the Challenge's limits), over printed samples where the aligned estimate is finite. NaN when nothing
      overlaps.
    - recovered: share of the printed window where the digitiser's output (before any alignment) is finite.
    """
    true = np.asarray(true, dtype=np.float64)
    n, L = true.shape
    if est is None:
        est = np.full_like(true, np.nan)
    est = np.asarray(est, dtype=np.float64)
    if est.shape != true.shape:
        raise ValueError(f"estimate shape {est.shape} != true shape {true.shape}")
    mask = np.asarray(mask, dtype=bool)
    est_window = np.where(mask, est, np.nan)
    out = {k: [] for k in ("snr", "snr_head", "snr_noshift", "r", "rmse_mv", "recovered", "shift_samples",
                           "shift_mv", "shift_used")}
    for j in range(L):
        ref = np.where(mask[:, j], true[:, j], np.nan)
        if not mask[:, j].any():
            for k in out:
                out[k].append(float("nan") if k != "shift_used" else False)
            continue
        e = est_window[:, j]
        c = challenge_lead(ref, e, fs)
        out["snr"].append(c["snr"])
        out["snr_head"].append(c["snr_head"])
        out["snr_noshift"].append(challenge_lead(ref, e, fs, no_shift=True)["snr"])
        a = c["aligned"][:n] if c["aligned"].size >= n else np.concatenate([c["aligned"], np.full(n - c["aligned"].size, np.nan)])
        ok = np.isfinite(ref) & np.isfinite(a)
        out["r"].append(_pearson(ref[ok], a[ok]) if ok.sum() >= 3 else float("nan"))
        out["rmse_mv"].append(float(np.sqrt(np.mean((ref[ok] - a[ok]) ** 2))) if ok.any() else float("nan"))
        out["recovered"].append(float(np.isfinite(est[mask[:, j], j]).mean()))
        out["shift_samples"].append(c["shift_samples"])
        out["shift_mv"].append(c["shift_mv"])
        out["shift_used"].append(c["shift_used"])
    res = {"leads": list(leads), **out}
    for k in ("snr", "snr_head", "snr_noshift", "r", "rmse_mv", "recovered"):
        v = np.asarray(out[k], dtype=np.float64)
        res[f"mean_{k}"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    res["any_output"] = bool(np.isfinite(est[mask]).any())
    return res
