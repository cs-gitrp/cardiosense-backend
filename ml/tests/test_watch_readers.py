"""Watch readers: Apple Health export.zip / CSVs (format as the Health app writes it) and watch PDFs (synthetic PDFs
built like the published descriptions: rows of tracing as vector paths on a grid, 25 mm/s, 10 mm/mV)."""
from __future__ import annotations

import io
import zipfile
import zlib

import numpy as np
import pytest

from cardiosense_ml.io.ecg import ECGInputError
from cardiosense_ml.watch.pdf import NOT_SUPPORTED, PT_PER_MM, read_watch_pdf
from cardiosense_ml.watch.readers import label_kind, parse_apple_csv, read_watch_files
from cardiosense_ml.watch.synthetic import apple_csv, strip


def _export_zip(entries: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, body in entries.items():
            zf.writestr(name, body)
    return buf.getvalue()


def test_label_kinds():
    cases = {"Sinus Rhythm": "sinus", "Atrial Fibrillation": "af", "Inconclusive": "inconclusive",
             "Poor Recording": "poor_recording", "Inconclusive Poor Recording": "poor_recording",
             "Heart Rate Over 150": "high_rate", "Inconclusive High Heart Rate": "high_rate",
             "Heart Rate Under 50": "low_rate", "Inconclusive Low Heart Rate": "low_rate", "Unclassified": "unclassified",
             "Unreadable": "poor_recording", "Not Set": "unknown", "": "unknown", None: "unknown",
             "Possible Atrial Fibrillation": "af", "Bradycardia": "low_rate", "Something new": "other"}
    for text, kind in cases.items():
        assert label_kind(text) == kind, text


def test_apple_csv_reads_everything_but_personal_fields():
    x, _, _ = strip(fs=512, seconds=30)
    s = parse_apple_csv(apple_csv(x, classification="Inconclusive", version="1"), "ecg_2026-12-01.csv")
    assert s.vendor == "apple" and s.fs == 512 and s.lead == "I" and s.label == "Inconclusive"
    assert s.kind == "inconclusive" and s.software_version == "1" and s.device == "Watch7,1"
    assert s.recorded == "2026-12-01T10:00:00+05:30"
    assert np.allclose(s.signal, x, atol=1e-6)  # µV -> mV
    assert "Jane" not in repr(s) and "1980" not in repr(s)


def test_apple_csv_decimal_comma_and_bad_files():
    x, _, _ = strip(fs=512, seconds=10)
    text = apple_csv(x).split("\n")
    head, body = text[:12], [ln for ln in text[12:] if ln]
    body = [f'"{ln.replace(".", ",")}"' if i % 2 else ln.replace(".", ",") for i, ln in enumerate(body)]
    s = parse_apple_csv("\n".join(head + body))
    assert np.allclose(s.signal, x, atol=1e-6)
    with pytest.raises(ECGInputError, match="sample rate"):
        parse_apple_csv("a,b\n1\n2\n")
    with pytest.raises(ECGInputError, match="no samples"):
        parse_apple_csv("Sample Rate,512 hertz\nLead,Lead I\n")
    with pytest.raises(ECGInputError, match="at least"):
        parse_apple_csv(apple_csv(x[:1000]))


def test_whole_export_zip_many_strips_sorted_by_date():
    a, _, _ = strip(seed=1)
    b, _, _ = strip(seed=2, hr=110)
    c, _, _ = strip(seed=3)
    z = _export_zip({
        "apple_health_export/export.xml": "<HealthData>" + "x" * 1000 + "</HealthData>",
        "apple_health_export/export_cda.xml": "<x/>",
        "apple_health_export/workout-routes/route_1.gpx": "<gpx/>",
        "apple_health_export/electrocardiograms/ecg_2026-12-03.csv": apple_csv(c, date="2026-12-03 08:00:00 +0530"),
        "apple_health_export/electrocardiograms/ecg_2026-12-01.csv": apple_csv(a, date="2026-12-01 21:15:02 +0530",
                                                                               classification="Inconclusive"),
        "apple_health_export/electrocardiograms/ecg_2026-12-02_1.csv": apple_csv(b, date="2026-12-02 07:00:00 +0530",
                                                                                 classification="Atrial Fibrillation"),
        "apple_health_export/electrocardiograms/ecg_broken.csv": "Name,X\nnot an ecg\n",
        "__MACOSX/apple_health_export/electrocardiograms/._ecg_2026-12-03.csv": "junk",
    })
    strips, errors = read_watch_files({"export.zip": z})
    assert [s.recorded[:10] for s in strips] == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert [s.kind for s in strips] == ["inconclusive", "af", "sinus"]
    assert strips[0].file == "export.zip/ecg_2026-12-01.csv"
    assert len(errors) == 1 and errors[0]["file"].endswith("ecg_broken.csv") and "sample rate" in errors[0]["error"]


def test_loose_csvs_and_errors_per_file():
    a, _, _ = strip(seed=4)
    strips, errors = read_watch_files({"ecg_1.csv": apple_csv(a).encode(), "photo.jpg": b"\xff\xd8\xff",
                                       "bad.zip": b"PK\x03\x04nonsense", "empty.zip": _export_zip({"readme.txt": "hi"})})
    assert len(strips) == 1
    by = {e["file"]: e["error"] for e in errors}
    assert "not a watch ECG" in by["photo.jpg"] and "damaged" in by["bad.zip"] and "no watch ECGs" in by["empty.zip"]


def test_zip_member_size_limit():
    z = _export_zip({"electrocardiograms/ecg_huge.csv": "Sample Rate,512 hertz\n" + "1\n" * 3_000_000})
    strips, errors = read_watch_files({"e.zip": z})
    assert not strips and "unpacked" in errors[0]["error"]


# ------------------------------------------------------------------------------------------------- PDFs

def _pdf(content: bytes, producer: bytes = b"Apple Health", compress: bool = True, extra_obj: bytes = b"") -> bytes:
    stream = zlib.compress(content) if compress else content
    filt = b"/Filter /FlateDecode " if compress else b""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 842 595] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< " + filt + b"/Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Producer (" + producer + b") >>" + extra_obj,
    ]
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    return bytes(out)


def _page(x: np.ndarray, fs: float = 512, scale: float = 1.0, segments: bool = False, grid: bool = True,
          text: bytes = b"(Sinus Rhythm) Tj", rows: int = 3) -> bytes:
    """Apple-like page: rows of 10 s at 25 mm/s and 10 mm/mV. scale != 1 draws in a scaled coordinate system
    (as a PDF shrunk to fit a page), with the grid drawn in the same system."""
    mm = PT_PER_MM
    c = [b"q", f"{scale} 0 0 {scale} 0 0 cm".encode()]
    if grid:
        c += [b"0.9 G 0.1 w"]
        for k in range(0, 261):
            xx = 40 + k * mm
            c.append(f"{xx:.3f} 60 m {xx:.3f} 540 l S".encode())
        for k in range(0, 97):
            yy = 60 + k * 5 * mm
            c.append(f"40 {yy:.3f} m {40 + 260 * mm:.3f} {yy:.3f} l S".encode())
    c += [b"BT /F1 9 Tf 40 560 Td " + text + b" ET",
          b"BT /F1 7 Tf 40 550 Td (25 mm/s, 10 mm/mV, Lead I, 512Hz, iOS 18.1, watchOS 11.1) Tj ET",
          b"BT /F1 7 Tf 400 560 Td (Recorded 2026-12-01 21:15:02) Tj ET", b"0 G 0.6 w"]
    per = int(10 * fs)
    for r in range(rows):
        seg = x[r * per:(r + 1) * per]
        base = 480 - r * 150
        pts = [(40 + i / fs * 25 * mm, base + v * 10 * mm) for i, v in enumerate(seg)]
        if segments:
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                c.append(f"{x0:.3f} {y0:.3f} m {x1:.3f} {y1:.3f} l S".encode())
        else:
            c.append(f"{pts[0][0]:.3f} {pts[0][1]:.3f} m".encode())
            c += [f"{a:.3f} {b:.3f} l".encode() for a, b in pts[1:]]
            c.append(b"S")
    c.append(b"Q")
    return b"\n".join(c)


def _corr(a, b, row: int = 5120):
    """Correlation after removing each printed row's median (the PDF has no absolute baseline)."""
    n = min(len(a), len(b))
    a, b = a[:n].copy(), b[:n].copy()
    for k in range(0, n, row):
        a[k:k + row] -= np.median(a[k:k + row])
        b[k:k + row] -= np.median(b[k:k + row])
    return float(np.corrcoef(a, b)[0, 1])


def test_pdf_vector_tracing_read_back():
    x, _, _ = strip(fs=512, seconds=30, pvc=(10,))
    s = read_watch_pdf(_pdf(_page(x)), "apple.pdf")
    assert s.vendor == "apple" and s.label == "Sinus Rhythm" and s.kind == "sinus" and s.source == "pdf-vector"
    assert s.recorded == "2026-12-01T21:15:02"
    assert abs(s.seconds - 30) < 0.05
    assert _corr(s.signal, x) > 0.99
    assert abs(np.ptp(s.signal) - np.ptp(x)) < 0.02  # mV scale right
    assert not any("assumed" in n or "true size" in n for n in s.notes)


def test_pdf_scaled_page_uses_the_grid_and_segment_paths_are_joined():
    x, _, _ = strip(fs=512, seconds=30, seed=3)
    s = read_watch_pdf(_pdf(_page(x, scale=0.7, segments=True), producer=b"AliveCor Kardia"), "k.pdf")
    assert s.vendor == "kardia" and abs(s.seconds - 30) < 0.1 and _corr(s.signal, x) > 0.99
    assert abs(np.ptp(s.signal) - np.ptp(x)) < 0.03
    # without a grid, a shrunk page cannot be scaled: it is read at true size, and says so
    s2 = read_watch_pdf(_pdf(_page(x, scale=1.0, grid=False), compress=False, producer=b"Withings"), "w.pdf")
    assert s2.vendor == "withings" and any("true size" in n for n in s2.notes) and _corr(s2.signal, x) > 0.99


def test_pdf_label_unreadable_text_and_refusals():
    x, _, _ = strip(fs=512, seconds=30)
    s = read_watch_pdf(_pdf(_page(x, text=b"<0012003400560078> Tj"), producer=b"Samsung Health Monitor"))
    assert s.vendor == "samsung" and s.label is None and any("label could not be read" in n for n in s.notes)
    s = read_watch_pdf(_pdf(_page(x, text=b"[(Incon) -20 (clusive)] TJ"), producer=b"Fitbit"))
    assert s.vendor == "fitbit" and s.kind == "inconclusive"
    with pytest.raises(ECGInputError, match="no vector tracing"):
        read_watch_pdf(_pdf(b"q 100 0 0 50 0 0 cm /Im1 Do Q"))
    with pytest.raises(ECGInputError, match="encrypted"):
        read_watch_pdf(_pdf(_page(x), extra_obj=b"\n%x\n") .replace(b"/Root 1 0 R", b"/Root 1 0 R /Encrypt 7 0 R"))
    with pytest.raises(ECGInputError, match="several leads"):
        read_watch_pdf(_pdf(_page(x, text=b"(Lead I  Lead II  Lead III  aVR  aVL  aVF) Tj")))
    with pytest.raises(ECGInputError, match="not a PDF"):
        read_watch_pdf(b"hello")
    assert NOT_SUPPORTED.startswith("Not supported yet")


def test_pdf_through_the_file_reader_and_in_a_zip():
    x, _, _ = strip(fs=512, seconds=30)
    pdf = _pdf(_page(x))
    strips, errors = read_watch_files({"a.pdf": pdf, "b.zip": _export_zip({"ecgs/b.pdf": pdf})})
    assert len(strips) == 2 and not errors and all(s.source == "pdf-vector" for s in strips)
