"""Photo reading, product side (no torch): reading uploads, geometry back to the photo, lead regions and image
quality, refusals, and the signal handed to the model (NaN where a lead is not printed)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml.io.ecg import LEADS
from cardiosense_ml.io.readers import read_ecg
from cardiosense_ml.vision import photo
from cardiosense_ml.vision.render import render_printout

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "ml" / "samples"
RECORDED = ROOT / "api" / "tests" / "data" / "photo_recorded_1avb.npz"


def _demo(name="ptbxl00057_norm"):
    h = SAMPLES / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


def _png(im, fmt="PNG", **kw) -> bytes:
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


@pytest.fixture(scope="module")
def printout():
    e = _demo()
    return e, render_printout(e.signal, e.fs)


def test_sniff():
    assert photo.sniff(b"\x89PNG\r\n\x1a\n....") == "png"
    assert photo.sniff(b"\xff\xd8\xff\xe0....") == "jpeg"
    assert photo.sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "webp"
    assert photo.sniff(b"\x00\x00\x00\x18ftypheic\x00\x00") == "heic"
    assert photo.sniff(b"%PDF-1.7\n") == "pdf"
    assert photo.sniff(b"hello") is None and photo.sniff(b"") is None


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_load_page_formats(printout, fmt):
    _, im = printout
    p = photo.load_page(_png(im, fmt))
    assert (p.width, p.height) == im.size and p.rgb.shape == (im.size[1], im.size[0], 3) and p.rgb.dtype == np.uint8


def test_load_page_pdf(printout):
    pytest.importorskip("pypdfium2")
    _, im = printout
    pdf = io.BytesIO()
    im.save(pdf, "PDF", resolution=200)
    two = io.BytesIO()
    im.save(two, "PDF", resolution=200, save_all=True, append_images=[im])
    p = photo.load_page(pdf.getvalue())
    assert p.kind == "pdf" and p.rgb.shape[2] == 3 and min(p.rgb.shape[:2]) > 1000
    assert "page 1 was read" in " ".join(photo.load_page(two.getvalue()).notes)


def test_load_page_exif_rotation(printout):
    _, im = printout
    small = im.resize((im.width // 2, im.height // 2))
    exif = small.getexif()
    exif[0x0112] = 6  # camera held sideways: viewers turn it 90 degrees
    p = photo.load_page(_png(small.rotate(90, expand=True), "JPEG", exif=exif))
    assert (p.width, p.height) == small.size  # turned upright before anything else


def test_load_page_refusals(printout):
    _, im = printout
    with pytest.raises(photo.PhotoError) as e:
        photo.load_page(b"just some text, not an image")
    assert e.value.code == "unsupported" and e.value.status == 415
    with pytest.raises(photo.PhotoError) as e:
        photo.load_page(_png(im.resize((200, 140))))
    assert e.value.code == "unreadable" and e.value.extra["reason"] == "too_small"
    # nothing was ever looked at here, so "no lead labels were found" would be a finding nobody made: the field is
    # absent, not false. A thumbnail needs a bigger picture, not a better photograph of a printout.
    assert "ecg_found" not in e.value.extra and "leads" not in e.value.extra
    with pytest.raises(photo.PhotoError) as e:
        photo.load_page(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    assert e.value.code == "not_image"


def test_large_image_is_scaled_but_coordinates_stay_in_upload_pixels(printout):
    _, im = printout
    big = im.resize((5000, 3535))
    p = photo.load_page(_png(big))
    assert (p.width, p.height) == (5000, 3535) and max(p.rgb.shape[:2]) == photo.MAX_SIDE


def test_homography_and_geometry():
    src = np.array([[100, 50], [900, 80], [950, 700], [60, 680]], float)
    dst = np.array([[0, 0], [1000, 0], [1000, 700], [0, 700]], float)
    H = photo._homography(src, dst)
    p = H @ np.c_[src, np.ones(4)].T
    assert np.allclose((p[:2] / p[2]).T, dst, atol=1e-6)
    out = {"crop_y": 10, "rotated": False, "pre_rotation_hw": [700, 1000], "resampled_hw": [700, 1000],
           "source_points": src, "dest_points": dst}
    g = photo.Geometry(out, 2000, 1400)  # the upload was twice the size the tool worked at
    x, y = g(np.array([0.0, 1000.0]), np.array([-10.0, 690.0]))  # aligned corners (crop_y added back)
    assert np.allclose(np.c_[x, y], [[200, 100], [1900, 1400]], atol=1e-6)


def test_geometry_rotation():
    # a portrait page turned 90 degrees clockwise by torch.rot90(k=3): turned (x, y) came from (y, H0 - 1 - x)
    H0, W0 = 800, 600
    corners = np.array([[0, 0], [W0, 0], [W0, H0], [0, H0]], float)
    out = {"crop_y": 0, "rotated": True, "pre_rotation_hw": [H0, W0], "resampled_hw": [H0, W0],
           "source_points": corners, "dest_points": corners}
    g = photo.Geometry(out, W0, H0)
    x, y = g(np.array([0.0]), np.array([0.0]))
    assert (x[0], y[0]) == pytest.approx((0.0, H0 - 1))


def test_synthetic_output_regions_quality_and_overlay(printout):
    e, im = printout
    out = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    reg = photo.lead_regions(out)
    assert set(reg) == set(LEADS)
    assert any(g["win0"] == 0 and g["win1"] == 4000 for g in reg["II"])  # the rhythm strip: the whole row
    assert all(g["win1"] - g["win0"] == 1000 for g in reg["V3"])  # a 3x4 cell: a quarter of the width
    page = photo.load_page(_png(im))
    r = photo.read_page(page, out)
    q = r.image["quality"]["leads"]
    assert all(v["level"] == "full" and v["recovered"] == 1.0 for v in q.values())
    assert "NOT accuracy" in r.image["quality"]["what"] and r.image["quality"]["accuracy_by_image_kind"]["source"]
    # the V1 box sits where the renderer drew V1: third column (x from 20 + 125 to 20 + 187.5 mm), first row (70 mm)
    box = np.array(r.image["leads"]["V1"]["boxes"][0])
    assert box[:, 0].min() == pytest.approx(145 * 8, abs=8) and box[:, 0].max() == pytest.approx(207.5 * 8, abs=8)
    assert box[:, 1].min() < 70 * 8 < box[:, 1].max()
    trace = np.array(r.image["leads"]["V1"]["traces"][0])
    assert len(trace) <= photo.POLYLINE_POINTS and abs(np.median(trace[:, 1]) - 70 * 8) < 3 * 8


def test_signal_has_nan_where_not_printed(printout):
    e, im = printout
    out = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    r = photo.read_page(photo.load_page(_png(im)), out)
    sig = r.signal
    assert sig.shape == (5000, 12) and r.fs == 500
    fin = np.isfinite(sig).mean(axis=0)
    assert fin[LEADS.index("II")] == pytest.approx(1.0) and np.allclose(np.delete(fin, 1), 0.25, atol=0.01)
    assert np.isnan(sig).mean() > 0.6  # far beyond the 20% the file-upload check allows: never sent through it
    v1 = LEADS.index("V1")
    win = slice(2600, 3700)  # inside V1's printed quarter
    assert np.corrcoef(sig[win, v1], e.signal[win, v1])[0, 1] > 0.98


def test_refusals_from_digitiser_output(printout):
    e, im = printout
    page = photo.load_page(_png(im))
    base = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    empty = {**base, "rows_px": np.full((0, 100), np.nan), "n_detected": 0}
    with pytest.raises(photo.PhotoError) as x:
        photo.read_page(page, empty)
    assert x.value.code == "not_ecg"
    lost = {**base, "n_detected": 1, "layout_cost": float("inf")}
    with pytest.raises(photo.PhotoError) as x:
        photo.read_page(page, lost)
    assert x.value.code == "layout_unknown" and x.value.extra["layouts"] == ["3x4", "6x2", "12x1"]
    r = photo.read_page(page, lost, layout_hint="3x4")  # the person picked the layout: read it
    assert r.image["layout_detail"]["picked_by_person"] == "3x4" and "as you chose" in " ".join(r.notes)
    blank = {**base, "canonical_uv": np.full_like(base["canonical_uv"], np.nan)}
    with pytest.raises(photo.PhotoError) as x:
        photo.read_page(page, blank)
    assert x.value.code == "unreadable"


def test_overlay_failure_degrades(printout, monkeypatch):
    e, im = printout
    out = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)

    def boom(*a, **k):
        raise RuntimeError("geometry broke")

    monkeypatch.setattr(photo, "overlay_and_quality", boom)
    r = photo.read_page(photo.load_page(_png(im)), out)
    assert np.isfinite(r.signal).any() and "overlay could not be drawn" in " ".join(r.notes)
    assert all(v["boxes"] == [] for v in r.image["leads"].values())


def test_page_seconds():
    assert photo.page_seconds({"first": 0, "last": 1999, "px_per_mm": 8.0}) == (10.0, pytest.approx(10.0))
    s, m = photo.page_seconds({"first": 0, "last": 999, "px_per_mm": 8.0})  # 125 mm: a 5 s strip
    assert s == pytest.approx(5.0) and m == pytest.approx(5.0)


def test_layout_family():
    assert photo.layout_family("3x4+1R") == "3x4" and photo.layout_family("3x4+3R_V1_II_V5") == "3x4"
    assert photo.layout_family("standard_6x2_with_r1") == "6x2" and photo.layout_family("cabrera_12x1") == "12x1"
    assert photo.layout_family("precordial_6x1") == "6x1" and photo.layout_family("standard_3x1") == "unknown"


@pytest.mark.skipif(not RECORDED.exists(), reason="recorded digitiser output not present")
def test_recorded_real_digitiser_output():
    """The real tool's output (Open-ECG-Digitizer 345f44e, resample 1000) for our rendered 1AVB printout."""
    e = _demo("ptbxl00218_1avb")
    im = render_printout(e.signal, e.fs, header=["Age: 61 Yrs   Sex: Male", "Date: 05-03-24  09:15"],
                         statements=["Sinus rhythm with 1st degree A-V block", "Borderline ECG"])
    out = photo.load_output(RECORDED)
    assert out["layout_name"] == "3x4+1R" and int(out["x_offset"]) > 0
    r = photo.read_page(photo.load_page(_png(im)), out)
    assert r.image["layout"] == "3x4" and r.image["scale"]["seconds"] == 10.0
    ii = LEADS.index("II")
    a, b = r.signal[:, ii], e.signal[:, ii]
    ok = np.isfinite(a)
    assert ok.mean() > 0.95
    lags = range(-40, 41, 2)  # the tool's trace starts at the calibration pulse: allow a small shift, as the
    best = max(np.corrcoef(np.roll(a, k)[np.isfinite(np.roll(a, k))], b[np.isfinite(np.roll(a, k))])[0, 1]
               for k in lags)  # Challenge SNR does
    # recorded at resample 1000 (all a 16 GB PC can hold): the 1 mm grid is at the edge of what the tool can
    # resolve there (it measured 3.66 px/mm where the truth is 3.37), so amplitude and time are a few percent off and
    # the match is loose; the Space runs at 3000 (the benchmark's setting). This pins the recorded behaviour.
    assert best > 0.45
    assert out["px_per_mm"] == pytest.approx(3.66, abs=0.05)
    # the overlay lands on the rendered lead: V2's traced line sits on its row (105 mm, at 8 px/mm)
    tr = np.array(r.image["leads"]["V2"]["traces"][0])
    assert abs(np.median(tr[:, 1]) - 105 * 8) < 5 * 8
    assert 145 * 8 - 40 < tr[:, 0].min() and tr[:, 0].max() < 207.5 * 8 + 40
    assert json.dumps(r.image)  # JSON-safe


def _claims_an_ecg(message: str) -> bool:
    """Does this refusal tell the person their picture holds an ECG? The wording measured in
    ml/results/photo_refusal.json: 39 of 200 everyday photographs were told, in effect, that theirs did.

    The first version of this test asked for "ecg traces" anywhere in the message, which the honest `not_ecg`
    wording contains as "we found **no** ECG traces or lead labels". It scored a denial as a claim, and the
    measurement built on it reported 184 of 200 photographs wrongly told when the truth was the reverse
    (25 Dec 2026). A phrase test has to carry its negation."""
    m = message.lower()
    return "we found ecg traces" in m or "the traces from this photo" in m


def test_the_claim_test_does_not_mistake_a_denial_for_a_claim():
    """The bug this file shipped on 24 Dec, pinned so it cannot come back."""
    assert not _claims_an_ecg("This doesn't look like an ECG printout: we found no ECG traces or lead labels. "
                              "Send a photo of the whole printout, flat and in good light.")
    assert _claims_an_ecg("We found ECG traces but could not tell how the leads are arranged on the page.")
    assert _claims_an_ecg("We could not read enough of the traces from this photo (2 of 12 leads).")
    assert not _claims_an_ecg("We could not read this as an ECG printout: we found lines across the page, but no "
                              "lead labels.")
    assert not _claims_an_ecg("We could not read this as an ECG printout: only 2 of 12 leads came out, and we "
                              "found no lead labels.")


def test_no_lead_labels_is_never_told_its_picture_holds_an_ecg(printout):
    """A photo of somebody's lunch must not be told to "pick the layout that matches your printout". The evidence
    used is the one the not_ecg rule already tests - lead labels read off the page - so no cut-off moves: every
    refusal below fires on exactly the rule it fired on before, only the words change."""
    e, im = printout
    page = photo.load_page(_png(im))
    base = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    blank = np.full_like(base["canonical_uv"], np.nan)
    for n_det in range(0, photo.LABELS_SEEN + 1):            # no lead labels worth the name
        lost = {**base, "n_detected": n_det, "layout_cost": float("inf")}
        with pytest.raises(photo.PhotoError) as x:
            photo.read_page(page, lost)
        assert x.value.code == "layout_unknown" and x.value.extra["ecg_found"] is False
        assert not _claims_an_ecg(str(x.value)), str(x.value)
        assert "If it is a printout, pick its layout." in str(x.value)   # a real printout keeps its way through
        assert x.value.extra["layouts"] == ["3x4", "6x2", "12x1"]
        with pytest.raises(photo.PhotoError) as y:
            photo.read_page(page, {**lost, "canonical_uv": blank, "layout_cost": 0.0}, layout_hint="3x4")
        assert y.value.code == "unreadable" and y.value.extra["ecg_found"] is False
        assert y.value.extra["reason"] == "too_little_traced" and y.value.extra["leads"]
        assert not _claims_an_ecg(str(y.value)), str(y.value)
    for n_det in (photo.LABELS_SEEN + 1, 12):                # labels read: saying "we found ECG traces" is honest
        found = {**base, "n_detected": n_det, "layout_cost": float("inf")}
        with pytest.raises(photo.PhotoError) as x:
            photo.read_page(page, found)
        assert x.value.code == "layout_unknown" and x.value.extra["ecg_found"] is True
        assert "We found ECG traces" in str(x.value)
        with pytest.raises(photo.PhotoError) as y:
            photo.read_page(page, {**found, "canonical_uv": blank, "layout_cost": 0.0}, layout_hint="3x4")
        assert y.value.code == "unreadable" and y.value.extra["ecg_found"] is True
        assert "of 12 leads" in str(y.value)


def test_which_refusal_fires_did_not_change(printout):
    """The wording change must not move a single refusal. LABELS_SEEN replaced an inline 2 in the not_ecg rule:
    these are the four corners of that rule, as they were before."""
    e, im = printout
    page = photo.load_page(_png(im))
    base = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    empty = np.full((0, 100), np.nan)
    assert photo.LABELS_SEEN == 2
    for rows_px, n_det, code in [(empty, photo.LABELS_SEEN, "not_ecg"),        # no traces, no labels
                                 (empty, photo.LABELS_SEEN + 1, "layout_unknown"),  # no traces, labels read
                                 (base["rows_px"], photo.LABELS_SEEN, "layout_unknown"),   # traces, no labels
                                 (base["rows_px"], photo.LABELS_SEEN + 1, "layout_unknown")]:
        with pytest.raises(photo.PhotoError) as x:
            photo.check_page({**base, "rows_px": rows_px, "n_detected": n_det, "layout_cost": float("inf")})
        assert x.value.code == code, (n_det, code)
    photo.check_page({**base, "n_detected": 0, "layout_cost": float("inf")}, layout_hint="3x4")  # they chose: read it
    assert photo.labels_found({"n_detected": None}) is False and photo.labels_found({}) is False
