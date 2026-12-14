"""Digitiser adapters and page layouts: lead order, Cabrera pages, printed time windows, units, NaN handling."""
from __future__ import annotations

import numpy as np
import pytest

from cardiosense_ml.io.ecg import LEADS
from cardiosense_ml.vision import digitisers as dg
from cardiosense_ml.vision import metrics as M


def _truth(fs=500, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return np.stack([(0.4 + 0.07 * j) * np.sin(2 * np.pi * (1.0 + 0.03 * j) * t + j)
                     + 0.8 * np.exp(-((t % 0.85) - 0.3) ** 2 / 0.0002) * (1 if j % 3 else -1)
                     + rng.normal(0, 0.003, n) for j in range(12)], 1).astype(np.float32)


def test_ge_3x4_printed_windows():
    m = dg.printed_mask("3x4", 5000, 500)
    win = lambda lead: np.flatnonzero(m[:, LEADS.index(lead)])  # noqa: E731
    assert win("I")[[0, -1]].tolist() == [0, 1249]
    assert win("aVR")[[0, -1]].tolist() == [1250, 2499]
    assert win("aVF")[[0, -1]].tolist() == [1250, 2499]
    assert win("V2")[[0, -1]].tolist() == [2500, 3749]
    assert win("V6")[[0, -1]].tolist() == [3750, 4999]
    assert m[:, LEADS.index("II")].all()  # the 10 s rhythm strip
    assert m.sum() == 11 * 1250 + 5000
    m1k = dg.printed_mask("3x4", 10000, 1000)  # the window is in seconds, not samples
    assert np.flatnonzero(m1k[:, LEADS.index("V1")])[[0, -1]].tolist() == [5000, 7499]


def test_6x1_pages_print_every_lead_for_the_whole_record():
    assert dg.printed_mask("6x1", 5000, 1000).all()
    with pytest.raises(ValueError):
        dg.printed_mask("2x6", 10, 500)


def test_cabrera_page_names_map_to_limb_leads():
    from cardiosense_ml.io.ecg import canonical_lead, is_inverted
    assert sorted(canonical_lead(x) for x in dg.CABRERA_LIMB_PAGE) == sorted(dg.LIMB_LEADS)
    assert [is_inverted(x) for x in dg.CABRERA_LIMB_PAGE] == [False, False, True, False, False, False]


def test_open_ecg_units_order_and_length():
    true = _truth()
    uv = true * 1000.0
    out = dg.from_open_ecg(uv, 5000)
    assert out.shape == (5000, 12) and out.dtype == np.float32
    np.testing.assert_allclose(out, true, atol=1e-4)
    # a different target_num_samples (the tool's own default is 5000 / 10000) is resampled to the true length
    long = np.repeat(uv, 2, axis=0)
    assert dg.from_open_ecg(long, 5000).shape == (5000, 12)


def test_open_ecg_keeps_nan_and_filters_page_leads():
    true = _truth(fs=1000)
    uv = true * 1000.0
    uv[100:200, LEADS.index("V3")] = np.nan
    out = dg.from_open_ecg(uv, 5000, leads_on_page=dg.CHEST_LEADS)
    assert np.isnan(out[100:200, LEADS.index("V3")]).all()
    assert np.isfinite(out[:100, LEADS.index("V3")]).all()
    assert np.isnan(out[:, [LEADS.index(l) for l in dg.LIMB_LEADS]]).all()  # not on the chest page
    out = dg.from_open_ecg(uv, 5000, leads_on_page=dg.CABRERA_LIMB_PAGE)
    assert np.isfinite(out[:, LEADS.index("aVR")]).all()   # '-aVR' on the page means lead aVR
    assert np.isnan(out[:, LEADS.index("V1")]).all()
    empty = np.full_like(uv, np.nan)
    assert dg.from_open_ecg(empty, 5000) is None
    assert dg.from_open_ecg(None, 5000) is None
    with pytest.raises(ValueError):
        dg.from_open_ecg(uv[:, :6], 5000)


def test_open_ecg_cabrera_avr_is_not_flipped_twice():
    """The tool's _canonicalize_lines multiplies the '-aVR' row by -1 before writing column aVR (lead_identifier.py,
    `sign = -1` for names starting with '-'); the adapter must take that column as is."""
    true = _truth(fs=1000)
    page_row_minus_avr = -true[:, LEADS.index("aVR")]          # what the paper shows
    canonical = np.full((5000, 12), np.nan, np.float32)
    canonical[:, LEADS.index("aVR")] = -1 * page_row_minus_avr * 1000  # what the tool writes (uV)
    out = dg.from_open_ecg(canonical, 5000, leads_on_page=dg.CABRERA_LIMB_PAGE)
    assert np.corrcoef(out[:, LEADS.index("aVR")], true[:, LEADS.index("aVR")])[0, 1] > 0.999


def test_combine_pages_takes_each_lead_from_its_own_page():
    true = _truth(fs=1000)
    limb = true.copy()
    limb[:, 6:] = 99.0   # anything the limb page claims about chest leads is ignored
    chest = true.copy()
    chest[:, :6] = -99.0
    out = dg.combine_pages({"l": limb, "p": chest})
    np.testing.assert_array_equal(out, true)
    only_chest = dg.combine_pages({"l": None, "p": chest})
    assert np.isnan(only_chest[:, :6]).all() and np.isfinite(only_chest[:, 6:]).all()
    assert dg.combine_pages({"l": None, "p": None}) is None


def _oxford_like(true, fs):
    """What the Oxford tool returns for a near-perfect read of a GE 3x4 page: 2.5 s per short lead from its own
    t = 0, 10 s for lead II (the rhythm strip), all at 500 Hz. A small ripple is added because an exact copy scores
    NaN in the Challenge code."""
    step = int(round(fs / dg.OXFORD_FS))
    out = {}
    for lead in LEADS:
        x = true[::step, LEADS.index(lead)]
        if lead == "II":
            out[lead] = x[:5000]
        else:
            k = dg.column_of(lead)
            out[lead] = x[k * 1250:(k + 1) * 1250]
    return {k: v + 0.005 * np.cos(0.7 * np.arange(v.size)) for k, v in out.items()}


@pytest.mark.parametrize("fs", [500, 1000])
def test_oxford_short_leads_go_to_their_printed_column(fs):
    true = _truth(fs=fs, n=int(10 * fs))
    est = dg.from_oxford(_oxford_like(true, fs), true.shape[0], fs)
    mask = dg.printed_mask("3x4", true.shape[0], fs)
    assert np.array_equal(np.isfinite(est), mask)  # exactly the printed windows, nothing else
    s = M.score(true, est, mask, fs, LEADS)
    assert min(s["recovered"]) > 0.99
    assert min(s["r"]) > 0.99
    assert np.nanmin(s["snr"]) > 20


def test_oxford_placement_matters():
    """Placed at t = 0 (the tool's own padding) instead of its column, a short lead scores about 0 dB."""
    true = _truth()
    raw = _oxford_like(true, 500)
    wrong = np.full_like(true, np.nan)
    for lead, v in raw.items():
        wrong[: v.size, LEADS.index(lead)] = v
    mask = dg.printed_mask("3x4", 5000, 500)
    right = M.score(true, dg.from_oxford(raw, 5000, 500), mask, 500, LEADS)
    bad = M.score(true, wrong, mask, 500, LEADS)
    j = LEADS.index("V5")
    assert right["snr"][j] > 20 and bad["snr"][j] < 1


def test_oxford_edge_cases():
    assert dg.from_oxford({}, 5000, 500) is None
    assert dg.from_oxford({"not-a-lead": np.ones(1250)}, 5000, 500) is None
    with pytest.raises(ValueError):
        dg.from_oxford({"I": np.ones(1250)}, 5000, 1000, layout="6x1")
    out = dg.from_oxford({"aVL": np.full(1250, 0.5), "V4": np.full(5000, 0.2)}, 5000, 500)
    assert np.isfinite(out[1250:2500, LEADS.index("aVL")]).all() and np.isnan(out[:1250, LEADS.index("aVL")]).all()
    assert np.isfinite(out[:, LEADS.index("V4")]).all()  # a 10 s vector spans the record whatever its lead


def test_resample_nan():
    x = np.arange(10, dtype=float)[:, None]
    np.testing.assert_allclose(dg.resample_nan(x, 19)[:, 0], np.linspace(0, 9, 19))
    x[4] = np.nan
    y = dg.resample_nan(x, 19)[:, 0]
    assert np.isnan(y[7:10]).all() and np.isfinite(y[:7]).all() and np.isfinite(y[10:]).all()  # 3.5, 4, 4.5


def test_tool_processes_never_inherit_a_notebook_plot_backend(monkeypatch):
    import subprocess

    from cardiosense_ml.vision import tools

    seen = {}
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: seen.update(k) or subprocess.CompletedProcess(a, 0, "", ""))
    tools.sh(["python", "-c", "pass"], capture=True)
    assert seen["env"]["MPLBACKEND"] == "Agg"
