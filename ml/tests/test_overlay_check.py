"""The overlay-alignment instrument, checked against a page whose printed geometry is known exactly.

A measurement is only worth as much as the instrument that takes it. These tests put a *known* error into the
overlay and ask the instrument to read it back: that is the only way to know a 0.4 mm result means 0.4 mm.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml.io.readers import read_ecg
from cardiosense_ml.vision import overlay_check as oc
from cardiosense_ml.vision import photo
from cardiosense_ml.vision.render import render_printout

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "ml" / "samples"
PPM = 8.0  # render_printout's default: 8 pixels to the millimetre


@pytest.fixture(scope="module")
def drawn():
    h = SAMPLES / "ptbxl00057_norm.hea"
    e = read_ecg({h.name: h.read_bytes(), "ptbxl00057_norm.dat": (SAMPLES / "ptbxl00057_norm.dat").read_bytes()})
    im = render_printout(e.signal, e.fs)
    b = io.BytesIO()
    im.save(b, "PNG")
    page = photo.load_page(b.getvalue())
    out = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    return page, out, photo.read_page(page, out).image["leads"]


def _shifted(leads: dict, mm: float) -> dict:
    return {l: {"traces": [[[x, y + mm * PPM] for x, y in p] for p in v["traces"]]} for l, v in leads.items()}


def test_ink_is_the_trace_and_not_the_grid(drawn):
    page, _, _ = drawn
    mask = oc.ink_mask(page.rgb)
    assert mask.shape == page.rgb.shape[:2] and mask.dtype == bool
    # the printout is a pink grid (bright in red) with black traces: only the traces and the printed words are ink
    assert 0.002 < mask.mean() < 0.05, mask.mean()
    row = int(45 * PPM + 25 * PPM)          # the first row of leads, where a trace runs
    assert mask[row - 8:row + 8].any()
    blank = np.full((40, 40, 3), 255, np.uint8)
    assert not oc.ink_mask(blank).any()
    assert not oc.ink_mask(np.zeros((8, 8, 3), np.uint8)).any()   # an all-black frame: no paper, so no ink


def test_a_right_overlay_reads_as_right(drawn):
    page, out, leads = drawn
    a = oc.alignment(page.rgb, leads, out, page.width, page.height)
    assert a["median_mm"] == 0.0 and a["p95_mm"] <= 0.1
    assert a["within_1mm"] > 0.95 and a["no_ink_share"] < 0.01
    assert a["points"] > 1000 and len(a["distances_mm"]) == a["points"] - a["no_ink_found"]
    assert a["px_per_mm_uploaded"]["median"] == pytest.approx(PPM, abs=0.05)   # the page is flat: no spread
    assert a["leads"]["II"]["points"] > 100 and a["leads"]["II"]["median_mm"] == 0.0


@pytest.mark.parametrize("mm", [0.5, 1.0, 2.0])
def test_a_known_error_is_read_back_as_that_error(drawn, mm):
    """Put the overlay exactly `mm` off the ink and the instrument must say so. It reads 0.1 mm low at every
    distance: the printed line is 0.25 mm thick, so its near edge is reached first. That bias is the floor of the
    measure, and the reason a result of 0.1 mm must not be read as better than one of 0.0."""
    page, out, leads = drawn
    a = oc.alignment(page.rgb, _shifted(leads, mm), out, page.width, page.height)
    assert a["median_mm"] == pytest.approx(mm - 0.1, abs=0.15), (mm, a["median_mm"])
    assert a["p95_mm"] == pytest.approx(mm, abs=0.15)
    assert (a["within_1mm"] > 0.9) is (mm <= 1.0)


def test_nothing_to_compare_against_is_said_not_scored(drawn):
    """Where the paper shows no ink the point is counted as "no ink found", never as a distance of 0."""
    page, out, leads = drawn
    blank = np.full_like(page.rgb, 250)
    a = oc.alignment(blank, leads, out, page.width, page.height)
    assert a["no_ink_share"] == 1.0 and a["median_mm"] is None and a["distances_mm"] == []
    assert a["points"] > 1000 and a["no_ink_found"] == a["points"]
    far = oc.alignment(page.rgb, _shifted(leads, 20.0), out, page.width, page.height)  # off the row altogether
    assert far["no_ink_share"] > 0.5


def test_millimetres_are_the_digitisers_own_or_the_measure_refuses(drawn):
    page, out, leads = drawn
    with pytest.raises(ValueError, match="px_per_mm"):
        oc.alignment(page.rgb, leads, {**out, "px_per_mm": 0}, page.width, page.height)
    with pytest.raises(ValueError, match="no traced rows"):
        oc.alignment(page.rgb, leads, {**out, "rows_px": np.full((2, 4), np.nan)}, page.width, page.height)
    assert oc.alignment(page.rgb, {}, out, page.width, page.height)["points"] == 0


def test_half_a_lead_missing_is_counted_per_lead(drawn):
    page, out, leads = drawn
    one = {"V3": leads["V3"]}
    a = oc.alignment(page.rgb, one, out, page.width, page.height)
    assert set(a["leads"]) == {"V3"} and a["points"] == a["leads"]["V3"]["points"]


RECORDED = ROOT / "api" / "tests" / "data" / "photo_recorded_1avb.npz"


@pytest.mark.skipif(not RECORDED.exists(), reason="recorded digitiser output not present")
def test_the_real_tools_own_geometry_lands_on_the_ink():
    """The checks above use `synthetic_output`, whose geometry we wrote ourselves - so they prove the instrument,
    not the product. This one uses the real tool's recorded output (Open-ECG-Digitizer 345f44e) for our 1AVB
    printout: a different resample, a measured 3.66 px/mm, its own perspective fit. Two things are checked at once -
    that the overlay the site would draw sits on the printed trace, and that the millimetre conversion is right,
    because the page was rendered at exactly 8 px/mm and the instrument must rediscover that from the tool's
    geometry alone."""
    h = SAMPLES / "ptbxl00218_1avb.hea"
    e = read_ecg({h.name: h.read_bytes(), "ptbxl00218_1avb.dat": (SAMPLES / "ptbxl00218_1avb.dat").read_bytes()})
    im = render_printout(e.signal, e.fs, header=["Age: 61 Yrs   Sex: Male", "Date: 05-03-24  09:15"],
                         statements=["Sinus rhythm with 1st degree A-V block", "Borderline ECG"])
    out = photo.load_output(RECORDED)
    b = io.BytesIO()
    im.save(b, "PNG")
    page = photo.load_page(b.getvalue())
    leads = photo.read_page(page, out).image["leads"]
    a = oc.alignment(page.rgb, leads, out, page.width, page.height)
    assert a["px_per_mm_uploaded"]["median"] == pytest.approx(PPM, rel=0.01), a["px_per_mm_uploaded"]
    assert a["median_mm"] == 0.0 and a["p95_mm"] <= 0.5, (a["median_mm"], a["p95_mm"])
    assert a["within_1mm"] > 0.95 and a["no_ink_share"] < 0.02
    assert all(v["median_mm"] is not None and v["median_mm"] <= 0.5 for v in a["leads"].values())
    assert len(a["leads"]) == 12 and a["points"] > 1000
