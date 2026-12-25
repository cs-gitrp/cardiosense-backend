"""Printout text: header parsing (dates in Indian formats, intervals, axes), statement lines, printed vs measured,
and OCR itself on printouts we render (skipped where the OCR engine is not installed)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from cardiosense_ml.io.readers import read_ecg
from cardiosense_ml.vision import ocr
from cardiosense_ml.vision.render import render_printout

TODAY = dt.date(2026, 12, 18)
SAMPLES = Path(__file__).resolve().parents[2] / "ml" / "samples"


@pytest.mark.parametrize("text,iso,fmt,amb", [
    ("Date: 12/11/2026", "2026-11-12", "dd/mm/yyyy", True),     # day first, as printed in India
    ("25/11/2026", "2026-11-25", "dd/mm/yyyy", False),
    ("05-03-24", "2024-03-05", "dd/mm/yy", True),
    ("31.12.2025", "2025-12-31", "dd/mm/yyyy", False),
    ("12 Dec 2026", "2026-12-12", "dd-mon-yyyy", False),
    ("12-DEC-26", "2026-12-12", "dd-mon-yyyy", False),
    ("3rd March 2025", "2025-03-03", "dd-mon-yyyy", False),
    ("Dec 12, 2026", "2026-12-12", "mon-dd-yyyy", False),
    ("1993-08-10, 17:02:12", "1993-08-10", "yyyy-mm-dd", False),
    ("Date:1993-08-10.17:02:12", "1993-08-10", "yyyy-mm-dd", False),  # as OCR read a D0 header
    ("01/01/99", "1999-01-01", "dd/mm/yy", False),
])
def test_dates(text, iso, fmt, amb):
    d = ocr.parse_date(text, TODAY)
    assert d["iso"] == iso and d["format"] == fmt and d["ambiguous"] is amb


@pytest.mark.parametrize("text", ["13/14/2026", "31/02/2026", "12/12/2030", "no date here", "QT/QTc 380/415"])
def test_not_dates(text):
    assert ocr.parse_date(text, TODAY) is None


def test_header_ge_style():
    h = ocr.parse_header(["Name: Some Body   ID: 1234", "45Y/F 12-Dec-2026 10:41 AM", "Vent. rate 72 BPM",
                          "PR interval 164 ms", "QRS duration 92 ms", "QT/QTc 380/415 ms", "P-R-T axes 54 -12 33"],
                         TODAY)
    assert h["date"]["iso"] == "2026-12-12" and h["time"] == "10:41" and h["age_years"] == 45 and h["sex"] == "f"
    assert (h["heart_rate_bpm"], h["pr_ms"], h["qrs_ms"], h["qt_ms"], h["qtc_ms"]) == (72, 164, 92, 380, 415)
    assert h["axes_deg"] == {"p": 54, "qrs": -12, "t": 33}
    assert "name" not in h and "Some" not in str(h)  # names and IDs are never returned


def test_header_compact_and_pm():
    h = ocr.parse_header(["HR: 88 bpm PR: 150ms QRS: 90ms QT/QTcB: 360/436ms P/QRS/T: 60/70/45 deg",
                          "Age: 53 yrs  Sex: Male  Date: 05/03/2024 02:30 PM"], TODAY)
    assert (h["heart_rate_bpm"], h["pr_ms"], h["qrs_ms"], h["qt_ms"], h["qtc_ms"]) == (88, 150, 90, 360, 436)
    assert h["axes_deg"]["qrs"] == 70 and h["time"] == "14:30" and h["age_years"] == 53 and h["sex"] == "m"
    assert h["date"]["iso"] == "2024-03-05"


def test_header_empty():
    h = ocr.parse_header(["aVR", "25mm/s", "10mm/mV"], TODAY)
    assert all(v is None for v in h.values())


def test_statement_lines_keep_statements_only():
    lines = [{"text": t} for t in ["Name: Ramesh Kumar", "ID: 10806", "City Heart Clinic", "25mm/s 10mm/mV",
                                   "0.05-150 Hz", "aVR", "II", "Vent. rate 72 BPM", "Sinus rhythm",
                                   "Borderline ECG", "Unconfirmed report", "Repeat after two weeks",
                                   # misreads seen on real D0 photos (Kaggle, 18 Dec 2026)
                                   "enovo", "Height163.cm", "Weiohta72 Kg", "Sexn Male", "10mm/ml", "WeiohtE Zokg"]]
    got = ocr.statement_lines(lines)
    assert got == ["Sinus rhythm", "Borderline ECG", "Unconfirmed report", "Repeat after two weeks"]


def test_measured_vs_printed():
    header = {"heart_rate_bpm": 72, "pr_ms": 164, "qrs_ms": 92, "qt_ms": 380, "qtc_ms": 415,
              "axes_deg": {"p": 54, "qrs": 170, "t": 33}}
    ours = {"ok": True, "heart_rate_bpm": 75.0, "pr_ms": 210.0, "qrs_ms": 100.0, "qt_ms": float("nan"),
            "qtc_bazett_ms": 420.0, "qrs_axis_deg": -175.0}
    rows = {r["field"]: r for r in ocr.measured_vs_printed(header, ours)}
    assert not rows["heart_rate_bpm"]["flag"] and rows["heart_rate_bpm"]["difference"] == 3
    assert rows["pr_ms"]["flag"] and rows["pr_ms"]["tolerance"] == "30 ms"
    assert not rows["qrs_ms"]["flag"]
    assert rows["qt_ms"]["ours"] is None and not rows["qt_ms"]["flag"] and rows["qt_ms"]["note"]
    assert not rows["qtc_ms"]["flag"]
    assert rows["qrs_axis_deg"]["difference"] == 15 and not rows["qrs_axis_deg"]["flag"]  # 170 vs -175: 15 apart
    assert ocr.measured_vs_printed({"pr_ms": None}, ours) == []
    fast = ocr.measured_vs_printed({"heart_rate_bpm": 150}, {"heart_rate_bpm": 162.0})
    assert not fast[0]["flag"]  # 10% of 150 = 15 bpm allowed


def test_group_lines_joins_pieces_on_a_line():
    pieces = [{"text": "Sinus", "box": [10, 10, 60, 30], "score": 0.9},
              {"text": "rhythm", "box": [66, 11, 130, 31], "score": 0.9},
              {"text": "Borderline ECG", "box": [10, 40, 150, 60], "score": 0.9},
              {"text": "Date: 12/11/2026", "box": [900, 10, 1100, 30], "score": 0.9}]  # far right: its own field
    lines = ocr.group_lines(pieces)
    assert [l["text"] for l in lines] == ["Sinus rhythm", "Date: 12/11/2026", "Borderline ECG"]


def test_pdf_text_layer_is_preferred():
    p = ocr.read_printout(None, "Vent. rate 64 BPM\nSinus rhythm\nBorderline ECG\nDate: 12/11/2026", TODAY)
    assert p["text_source"] == "pdf text" and p["header"]["heart_rate_bpm"] == 64
    assert [s["matched"] for s in p["statements"]] == ["SINUS_RHYTHM", "BORDERLINE_ECG"]


def _demo(name="ptbxl00057_norm"):
    h = SAMPLES / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


HEADER = ["Name: Test Person", "Age: 47 Yrs   Sex: Female", "Date: 12/11/2026  10:41", "Vent. rate 64 BPM",
          "PR interval 160 ms", "QRS duration 90 ms", "QT/QTc 400/412 ms", "P-R-T axes 50 40 45"]
STATEMENTS = ["Sinus rhythm", "Possible Left atrial enlargement", "Septal infarct, age undetermined",
              "Borderline ECG", "Unconfirmed report"]


@pytest.fixture(scope="module")
def rendered():
    if ocr.engine() is None:
        pytest.skip("OCR engine (rapidocr_onnxruntime) not installed")
    e = _demo()
    return np.asarray(render_printout(e.signal, e.fs, header=HEADER, statements=STATEMENTS).convert("RGB"))


def test_ocr_reads_rendered_printout(rendered):
    p = ocr.read_printout(rendered, None, TODAY)
    assert p["available"] and p["text_source"] == "ocr"
    h = p["header"]
    assert h["date"]["iso"] == "2026-11-12" and h["date"]["ambiguous"] and h["time"] == "10:41"
    assert h["age_years"] == 47 and h["sex"] == "f"
    assert (h["heart_rate_bpm"], h["pr_ms"], h["qrs_ms"], h["qt_ms"], h["qtc_ms"]) == (64, 160, 90, 400, 412)
    assert h["axes_deg"] == {"p": 50, "qrs": 40, "t": 45}
    got = [s["matched"] for s in p["statements"]]
    assert got == ["SINUS_RHYTHM", "LAE", "SEPTAL_INFARCT_AU", "BORDERLINE_ECG", "UNCONFIRMED"]
    assert "Test Person" not in str(p)  # the name line is never passed on


def test_ocr_reads_a_photo_like_copy(rendered):
    """Smaller, blurred, darker and slightly turned: the text that matters still comes through."""
    from PIL import Image, ImageEnhance, ImageFilter

    im = Image.fromarray(rendered).resize((1600, 1131)).rotate(1.5, expand=True, fillcolor=(200, 200, 200))
    im = ImageEnhance.Brightness(im.filter(ImageFilter.GaussianBlur(1.0))).enhance(0.75)
    p = ocr.read_printout(np.asarray(im.convert("RGB")), None, TODAY)
    assert p["header"]["date"]["iso"] == "2026-11-12"
    assert {"SINUS_RHYTHM", "BORDERLINE_ECG"} <= {s["matched"] for s in p["statements"]}


def test_ocr_on_a_page_without_text():
    if ocr.engine() is None:
        pytest.skip("OCR engine not installed")
    e = _demo()
    p = ocr.read_printout(np.asarray(render_printout(e.signal, e.fs).convert("RGB")), None, TODAY)
    assert p["available"] and p["statements"] == [] and p["header"]["date"] is None


# ---------------------------------------------------------------- the hand-typed answer key for real printouts

def test_the_typed_answer_key_is_what_was_typed():
    """`d2_text_key.json` is the answer key for the OCR measurement on real hospital printouts (plan A11): 71
    statement lines typed by eye from twelve ECG-Image-Database D2 scans on 24 Dec 2026, before any OCR was run on
    them. A key that drifts afterwards is no key at all, so its shape is pinned here. Changing a line means
    re-reading that image and saying so in the file - never quietly matching what some engine happened to output."""
    import json
    from pathlib import Path

    from cardiosense_ml.vision import ocr as _ocr

    keys = {"d2_text_key.json": (12, 71), "d2_text_key_holdout.json": (12, 64), "d2_text_key_fresh.json": (12, 57)}
    seen: set[str] = set()
    for name, (n_rec, n_lines) in keys.items():
        k = json.loads(Path(_ocr.__file__).with_name(name).read_text(encoding="utf-8"))
        assert any(f.startswith("_typed_before") and k[f] is True for f in k), name
        assert len(k["records"]) == n_rec, name
        assert sum(len(v["statements"]) for v in k["records"].values()) == n_lines, name
        # the three sets must not overlap, or a "held-out" test is testing on pages already spent
        assert not (seen & set(k["records"])), f"{name} repeats a record from an earlier key"
        seen |= set(k["records"])
    assert len(seen) == 36
    key = json.loads(Path(_ocr.__file__).with_name("d2_text_key.json").read_text(encoding="utf-8"))
    assert key["_typed_before_any_ocr_was_run"] is True and key["_typed_on"] == "2026-12-24"
    recs = key["records"]
    for rid, v in recs.items():
        assert rid.startswith("D2_") and v["statements"], rid
        assert all(isinstance(s, str) and s.strip() == s and s for s in v["statements"]), rid
        assert set(v["measurements"]) == {"heart_rate_bpm", "p_axis_deg", "qrs_axis_deg", "t_axis_deg", "rr_ms",
                                          "p_ms", "pr_ms", "qrs_ms", "qt_ms", "qtcb_ms"}, rid
    # the images themselves are CC BY-ND and must not be copied into this repository
    assert "NOT copied into this repository" in key["_licence"]
    here = Path(_ocr.__file__).parent
    strays = [f for e in ("*.jpg", "*.jpeg", "*.png") for f in here.glob(e)]
    assert not strays, f"a printout image must not be committed here: {strays}"
