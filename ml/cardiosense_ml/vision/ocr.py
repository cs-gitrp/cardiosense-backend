"""Read the printed text of an ECG printout: the header (date, time, age, sex, rate, intervals, axis) and the
machine's statements, then compare the printed measurements with ours.

Engine: RapidOCR (`rapidocr_onnxruntime` 1.4.4, Apache-2.0): PaddleOCR's PP-OCRv4 detection and recognition models
(Apache-2.0) converted to ONNX and shipped inside the wheel (no download at run time), run on ONNX Runtime on the
CPU. Chosen because the plan names PaddleOCR (B3.10), the API already serves every model with ONNX Runtime, it needs
no system binary (Tesseract would need one on the Space and on Windows), and it holds about 120 MB while reading a
whole page (measured 18 Dec 2026: 5 s on a 2200 x 1700 page on this PC's CPU). A PDF with a text layer is read from
that layer instead.

Nothing here can fail a reading: every caller wraps it, and an engine that cannot load gives `available: false`.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re
import threading

import numpy as np

from .statements import looks_like_statement, match

MAX_SIDE = 2400   # the page is scaled down to this before OCR (printed header text stays legible)
MIN_SCORE = 0.5   # recognised pieces below this confidence are dropped

# printed vs measured: a difference above these is flagged as a possible reading problem (ours or the printout's).
# Fixed rules, not fitted: they allow for our learned boundaries' error against GE 12SL on files (median 2.6-3.8 ms,
# ml/FINDINGS.md) plus the digitiser's own error on a photo, which has not been measured per interval yet.
TOLERANCE = {"heart_rate_bpm": ("max(5 bpm, 10%)", lambda v: max(5.0, 0.10 * v)),
             "pr_ms": ("30 ms", lambda v: 30.0), "qrs_ms": ("20 ms", lambda v: 20.0),
             "qt_ms": ("40 ms", lambda v: 40.0), "qtc_ms": ("40 ms", lambda v: 40.0),
             "qrs_axis_deg": ("30 degrees", lambda v: 30.0)}
OURS = {"heart_rate_bpm": "heart_rate_bpm", "pr_ms": "pr_ms", "qrs_ms": "qrs_ms", "qt_ms": "qt_ms",
        "qtc_ms": "qtc_bazett_ms", "qrs_axis_deg": "qrs_axis_deg"}

_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def engine():
    """The OCR engine, loaded once; None if it cannot be loaded on this server."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _ENGINE = RapidOCR()
            except Exception:
                _ENGINE = False
        return _ENGINE or None


def read_lines(rgb: np.ndarray) -> list[dict]:
    """OCR one page -> text lines, top to bottom: [{"text", "box": [x0, y0, x1, y1], "score"}] in page pixels."""
    eng = engine()
    if eng is None:
        raise RuntimeError("OCR engine not available")
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    img = rgb
    if s < 1.0:
        from PIL import Image

        img = np.asarray(Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.BILINEAR))
    with _ENGINE_LOCK:  # one OCR at a time (memory)
        result, _ = eng(img)
    pieces = []
    for box, text, score in result or []:
        if float(score) < MIN_SCORE or not str(text).strip():
            continue
        b = np.asarray(box, float) / s
        pieces.append({"text": str(text).strip(), "box": [b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()],
                       "score": float(score)})
    return group_lines(pieces)


COLUMN_GAP = 3.0        # a gap wider than this many text heights is a column break wherever it happens
COLUMN_SUPPORT = 4      # ...and so is an x where this many printed lines all begin, however narrow the gap


def _column_starts(rows: list[list[dict]], tol: float) -> list[float]:
    """Where the page's columns begin. A printed form aligns its columns, so an x at which many different lines
    start is a column edge even when the gap before it is narrow - which is exactly the case this was written for:
    on a Schiller printout the measurement column sits less than three text heights from the statement column, so
    `685 ms` was being read as part of `Sinusrytme` (ml/FINDINGS.md, 24 Dec 2026)."""
    xs = sorted(q["box"][0] for row in rows for q in row)
    starts, i = [], 0
    while i < len(xs):
        j = i
        while j < len(xs) and xs[j] - xs[i] <= tol:
            j += 1
        if j - i >= COLUMN_SUPPORT:
            starts.append(float(np.median(xs[i:j])))
        i = j
    return starts


def _column_of(x: float, starts: list[float], tol: float) -> int | None:
    for k, c in enumerate(starts):
        if abs(x - c) <= tol:
            return k
    return None


def group_lines(pieces: list[dict]) -> list[dict]:
    """Join pieces that sit on the same printed line (vertical overlap > half the smaller height), left to right.
    A line is broken at a wide gap, and at a column the page itself shows (see _column_starts): printouts set
    fields in columns, and a statement glued to a number from the next column is not what the paper says."""
    pieces = sorted(pieces, key=lambda p: (p["box"][1] + p["box"][3]) / 2)
    rows: list[list[dict]] = []
    for p in pieces:
        y0, y1 = p["box"][1], p["box"][3]
        for row in rows:
            r0 = np.median([q["box"][1] for q in row])
            r1 = np.median([q["box"][3] for q in row])
            if min(y1, r1) - max(y0, r0) > 0.5 * min(y1 - y0, r1 - r0):
                row.append(p)
                break
        else:
            rows.append([p])
    heights = [q["box"][3] - q["box"][1] for row in rows for q in row]
    tol = 0.75 * float(np.median(heights)) if heights else 1.0
    starts = _column_starts(rows, tol)
    lines = []
    for ri, row in enumerate(rows):
        row.sort(key=lambda q: q["box"][0])
        cur = [row[0]]
        here = _column_of(row[0]["box"][0], starts, tol)
        for q in row[1:]:
            hgt = cur[-1]["box"][3] - cur[-1]["box"][1]
            col = _column_of(q["box"][0], starts, tol)
            wide = q["box"][0] - cur[-1]["box"][2] > COLUMN_GAP * max(hgt, 1)
            if wide or (col is not None and col != here):
                lines.append((ri, cur))
                cur = [q]
                here = col
            else:
                cur.append(q)
        lines.append((ri, cur))
    out = []
    for ri, ln in lines:
        out.append({"row": ri, "col": _column_of(ln[0]["box"][0], starts, tol),
                    "text": " ".join(q["text"] for q in ln),
                    "box": [round(min(q["box"][0] for q in ln), 1), round(min(q["box"][1] for q in ln), 1),
                            round(max(q["box"][2] for q in ln), 1), round(max(q["box"][3] for q in ln), 1)],
                    "score": round(float(np.mean([q["score"] for q in ln])), 3)})
    # by the printed row it came from, then left to right. Sorting on the raw y instead puts a value above its own
    # label when the two columns sit a few pixels apart, and then no amount of regex can pair "QRS" with "173 ms"
    # (25 Dec 2026: that is what splitting the columns broke, and this is the other half of the fix).
    out.sort(key=lambda l: (l["row"], l["box"][0]))
    return out


# ------------------------------------------------------------------------------------------------ header

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_name) if m})
_MONTHS["sept"] = 9
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"


def _year(y: str, today: dt.date) -> int:
    v = int(y)
    if len(y) == 2:
        v += 2000 if v <= today.year % 100 else 1900
    return v


def _valid(y: int, m: int, d: int, today: dt.date):
    try:
        x = dt.date(y, m, d)
    except ValueError:
        return None
    return x if dt.date(1950, 1, 1) <= x <= today + dt.timedelta(days=1) else None


def _unglue(t: str) -> str:
    """OCR drops spaces: "12/11/202610:41" -> "12/11/2026 10:41"."""
    return re.sub(r"(\d{1,2}[\-/.]\d{1,2}[\-/.]\d{4}|\d{4}[\-/.]\d{1,2}[\-/.]\d{1,2})(?=\d{1,2}:\d{2})", r"\1 ", t)


def parse_date(text: str, today: dt.date | None = None) -> dict | None:
    """The first date in the text. Numeric dates are read day first (dd/mm/yyyy, dd-mm-yy: the Indian and
    European order) unless the year comes first (yyyy-mm-dd); a numeric date that is valid both ways and whose
    two first numbers are both 12 or under is marked ambiguous. Month names in either order ("12 Dec 2026",
    "Dec 12, 2026", "12-DEC-26")."""
    today = today or dt.date.today()
    t = _unglue(text.lower())
    pats = [
        ("yyyy-mm-dd", r"(?<!\d)(\d{4})[\-/.](\d{1,2})[\-/.](\d{1,2})(?!\d)", lambda g: (_year(g[0], today), int(g[1]), int(g[2]))),
        ("dd-mon-yyyy", r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?[\s\-/.,]*" + _MON + r"[\s\-/.,]*(\d{4}|\d{2})(?!\d)",
         lambda g: (_year(g[2], today), _MONTHS[g[1][:4] if g[1][:4] == "sept" else g[1][:3]], int(g[0]))),
        ("mon-dd-yyyy", _MON + r"[\s\-/.]*(\d{1,2})(?:st|nd|rd|th)?[\s,\-/.]+(\d{4}|\d{2})(?!\d)",
         lambda g: (_year(g[2], today), _MONTHS[g[0][:4] if g[0][:4] == "sept" else g[0][:3]], int(g[1]))),
        ("dd/mm/yyyy", r"(?<!\d)(\d{1,2})[\-/.](\d{1,2})[\-/.](\d{4}|\d{2})(?!\d)", lambda g: (_year(g[2], today), int(g[1]), int(g[0]))),
    ]
    best = None
    for fmt, pat, conv in pats:
        for m in re.finditer(pat, t):
            try:
                y, mo, d = conv(m.groups())
            except (KeyError, ValueError):
                continue
            x = _valid(y, mo, d, today)
            if x is None:
                continue
            if best is None or m.start() < best[0]:
                amb = fmt == "dd/mm/yyyy" and int(m.group(1)) <= 12 and int(m.group(2)) <= 12 and m.group(1) != m.group(2)
                f = fmt if not (fmt == "dd/mm/yyyy" and len(m.group(3)) == 2) else "dd/mm/yy"
                best = (m.start(), {"iso": x.isoformat(), "text": text[m.start():m.end()], "format": f,
                                    "ambiguous": bool(amb)})
            break
    return best[1] if best else None


def _num(pat: str, text: str, lo: float, hi: float) -> float | None:
    m = re.search(pat, text, flags=re.I)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


def parse_header(lines: list[str], today: dt.date | None = None) -> dict:
    """Header fields from the printout's text lines. Absent fields are None; nothing else (no names, no IDs)."""
    text = "\n".join(lines)
    flat = _unglue(re.sub(r"[ \t]+", " ", text))
    h: dict = {"date": None, "time": None, "age_years": None, "sex": None, "heart_rate_bpm": None, "pr_ms": None,
               "qrs_ms": None, "qt_ms": None, "qtc_ms": None, "axes_deg": None}
    dated = [l for l in lines if re.search(r"date|dt\b|recorded|acq", l, re.I)]
    for cand in [*dated, *lines]:
        d = parse_date(cand, today)
        if d:
            h["date"] = d
            break
    for m in re.finditer(r"(?<![\d:/\-])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\s*(am|pm)?\b", flat, re.I):
        hh, mm = int(m.group(1)), int(m.group(2))
        if m.group(4):
            hh = hh % 12 + (12 if m.group(4).lower() == "pm" else 0)
        h["time"] = f"{hh:02d}:{mm:02d}" + (f":{int(m.group(3)):02d}" if m.group(3) else "")
        break
    h["age_years"] = (_num(r"\bage\s*[:\-]?\s*(\d{1,3})", flat, 0, 120)
                      or _num(r"(?<!\d)(\d{1,3})\s*(?:yrs?|years?|y)\b(?!\s*[a-z]{3})", flat, 0, 120))
    sx = re.search(r"\b(?:sex|gender)\s*[:\-]?\s*(male|female|m|f)\b", flat, re.I) or \
        re.search(r"\b(male|female)\b", flat, re.I) or re.search(r"(?<=\d)\s*(?:y|yrs?)?\s*/\s*(m|f)\b", flat, re.I)
    if sx:
        h["sex"] = "f" if sx.group(1).lower().startswith("f") else "m"
    h["heart_rate_bpm"] = (_num(r"(?:vent\.?\s*rate|heart\s*rate|\bhr|\brate|\bv\.?\s*rate)\s*[:\-]?\s*(\d{2,3})", flat, 15, 350)
                           or _num(r"(?<!\d)(\d{2,3})\s*(?:bpm|/min|b\.?p\.?m)", flat, 15, 350))
    qq = re.search(r"\bqt\s*/\s*qtc[a-z]*\s*[:\-]?\s*(\d{3})\s*/\s*(\d{3})", flat, re.I)
    if qq:
        h["qt_ms"], h["qtc_ms"] = float(qq.group(1)), float(qq.group(2))
    h["pr_ms"] = _num(r"\bpr(?:\s*int(?:erval)?)?\.?\s*[:\-]?\s*(\d{2,3})\s*(?:ms)?\b(?!\s*/)", flat, 40, 600)
    h["qrs_ms"] = _num(r"\bqrs(?:d|\s*dur(?:ation)?)?\.?\s*[:\-]?\s*(\d{2,3})\s*(?:ms)?\b(?!\s*/)(?!\s*(?:deg|°))", flat, 30, 300)
    if h["qt_ms"] is None:
        h["qt_ms"] = _num(r"\bqt(?:\s*int(?:erval)?)?\s*[:\-]?\s*(\d{3})\b", flat, 150, 800)
    if h["qtc_ms"] is None:
        h["qtc_ms"] = _num(r"\bqtc[a-z]*\s*[:\-]?\s*(\d{3})\b", flat, 150, 800)
    ax = (re.search(r"p\s*[-/]?\s*r\s*[-/]?\s*t\s*axes?\s*[:\-]?\s*(-?\d{1,3})\s*[ /]\s*(-?\d{1,3})\s*[ /]\s*(-?\d{1,3})", flat, re.I)
          or re.search(r"\bp\s*/\s*qrs\s*/\s*t\s*(?:axes?)?\s*[:\-]?\s*(-?\d{1,3})\s*/\s*(-?\d{1,3})\s*/\s*(-?\d{1,3})", flat, re.I))
    if ax:
        p, qrs, t = (int(g) for g in ax.groups())
        if all(-180 <= v <= 360 for v in (p, qrs, t)):
            h["axes_deg"] = {"p": p, "qrs": qrs, "t": t}
    elif (a := _num(r"\b(?:qrs\s*)?axis\s*[:\-]?\s*(-?\d{1,3})", flat, -180, 360)) is not None:
        h["axes_deg"] = {"p": None, "qrs": int(a), "t": None}
    return h


# lines that are header, labels or settings, never statements (and never returned: names and IDs stay out)
_NOT_STATEMENT = re.compile(
    r"\b(name|id|uhid|mrn|ip\s*no|op\s*no|reg|dob|birth|age|sex|gender|height|weight|ht|wt|bp|room|loc|ward|dept|"
    r"bed|hospital|clinic|centre|center|referred|ref\.?\s*by|confirmed|reviewed|technician|operator|tech|physician|"
    r"doctor|dr|date|time|page|speed|gain|filter|hz|mm/s|mm/mv|vent\.?\s*rate|pr\s*int|qrs\s*dur|qt/qtc|axes|"
    r"rate|bpm|ms|model|version|device|serial|order|acct|account|location|patient|race|med|medications?|"
    r"indication|history|comments?)\b", re.I)
_SETTINGS = re.compile(r"\d\s*(mm|hz|ms|bpm|spm|sec|kg|cm|lbs?)\b|~|\bmm/(s|mv)\b|\d\s*mm\s*/", re.I)
# what a printer puts on the paper about itself: a catalogue number, a CE mark, "page 1 of 2" in any language we
# have seen. These were being offered to people as things their own heart had said (ml/FINDINGS.md, 24 Dec 2026).
_CATALOGUE = re.compile(r"\b(art|cat)\.?\s*no\b|\bce\s*\d{4}\b|\blot\b|"
                        r"\bside\s*\d+\s*av\s*\d+|\bpage\s*\d+\s*of\s*\d+", re.I)
# header labels at the start of a word even when OCR glued or misspelt the rest ("Sexn Male", "Weiohta72 Kg")
_HEADER_PREFIX = re.compile(r"\b(sex|age|name|gender|h[ae]i?ght|we[il1][a-z]?h?t|dob|id[:.#]|pat)", re.I)
_LEADS = {"i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"}


def statement_lines(lines: list[dict]) -> list[str]:
    """The printed lines to offer a person as the machine's own statements.

    A printout sets its statements in one column, and the words alone cannot tell them from the rest: "Sinusrytme"
    is a statement in one word and "Best.prot." is a form label in one word. So where geometry is available the
    block is found by structure - the column carrying the most lines of prose - and only that column is offered.
    Measured 24 Dec 2026: 84% of what this function offered on a real hospital printout was not a statement at all,
    including the printer's catalogue number and the page number.

    Lines without a `col` (a caller that has no boxes, or a page whose columns were never found) fall back to the
    older behaviour, so nothing that worked before depends on the geometry being there."""
    kept: list[tuple[dict, str, bool]] = []
    for ln in lines:
        t = ln["text"].strip()
        words = re.findall(r"[A-Za-z0-9]+", t)
        if not words or all(w.lower() in _LEADS for w in words):
            continue
        known = bool(match(t)["matched"])
        if not known and (_NOT_STATEMENT.search(t) or _SETTINGS.search(t) or _HEADER_PREFIX.search(t)
                          or _CATALOGUE.search(t)):
            continue
        kept.append((ln, t, known))
    # Which block carries the writing? Grouped by where the surviving lines themselves begin, NOT by the column
    # starts used to split a line: those need several lines at the same x before they count one, so a page whose
    # interpretation is two lines long has no statement column at all, and then a column of axis labels wins by
    # default - that is how "T-akse 209" came to be offered as a finding about a heart (measured 25 Dec 2026).
    # Weighed in letters, not words: this engine runs words together on a dense header ("Normalelektriskakse"),
    # and counting words made the labels look wordier than the diagnosis beside them. Letters survive the joining.
    boxed = [(ln, t) for ln, t, _ in kept if ln.get("box")]
    if not boxed:          # a caller with no geometry: judge each line on its own words, as before
        return [t for _, t, known in kept if looks_like_statement(t) or known]
    heights = [ln["box"][3] - ln["box"][1] for ln, _ in boxed]
    tol = 0.75 * float(np.median(heights)) if heights else 1.0
    blocks: list[dict] = []
    for ln, t in sorted(boxed, key=lambda b: b[0]["box"][0]):
        x = ln["box"][0]
        n_letters = sum(ch.isalpha() for ch in t)
        if n_letters < 2 or n_letters < 0.5 * max(1, sum(ch.isalnum() for ch in t)):
            continue       # a line of numbers says nothing about where the writing is
        if blocks and x - blocks[-1]["x"] <= tol:
            blocks[-1]["letters"] += n_letters
        else:
            blocks.append({"x": x, "letters": n_letters})
    if not blocks:
        return [t for _, t, known in kept if looks_like_statement(t) or known]
    best_x = max(blocks, key=lambda b: b["letters"])["x"]
    # Everything in that column counts, however short. "Sinusrytme" is a whole statement in one word, and the
    # word-count test that keeps "Best.prot." out was throwing it away (measured 25 Dec 2026). Being in the block
    # is the evidence; the words are not. Plus anything the dictionary recognises, wherever it sits.
    return [t for ln, t, known in kept
            if known or (ln.get("box") and abs(ln["box"][0] - best_x) <= tol)]


def measured_vs_printed(header: dict, measurements: dict | None) -> list[dict]:
    """Per interval present on the printout: printed value, ours, difference, the tolerance and whether it is
    exceeded. Ours: our learned measurements on the digitised signal (QTc: Bazett)."""
    m = measurements or {}
    printed = {"heart_rate_bpm": header.get("heart_rate_bpm"), "pr_ms": header.get("pr_ms"),
               "qrs_ms": header.get("qrs_ms"), "qt_ms": header.get("qt_ms"), "qtc_ms": header.get("qtc_ms"),
               "qrs_axis_deg": (header.get("axes_deg") or {}).get("qrs")}
    rows = []
    for k, pv in printed.items():
        if pv is None:
            continue
        ov = m.get(OURS[k]) if m.get("ok", True) else None
        ov = float(ov) if isinstance(ov, (int, float)) and np.isfinite(ov) else None
        said, tol = TOLERANCE[k]
        diff = None if ov is None else ov - float(pv)
        if diff is not None and k == "qrs_axis_deg":
            diff = (diff + 180) % 360 - 180
        rows.append({"field": k, "printed": float(pv), "ours": None if ov is None else round(ov, 1),
                     "difference": None if diff is None else round(diff, 1), "tolerance": said,
                     "flag": bool(diff is not None and abs(diff) > tol(float(pv))),
                     "note": None if ov is not None else "we could not measure this from the photo"})
    return rows


def read_printout(rgb: np.ndarray | None, pdf_text: str | None = None, today: dt.date | None = None) -> dict:
    """The `printout` block without measured_vs_printed (the API adds it once the reading exists)."""
    if pdf_text and len(re.findall(r"[A-Za-z]{3,}", pdf_text)) >= 3:
        lines = [{"text": l.strip(), "box": None, "score": None} for l in pdf_text.splitlines() if l.strip()]
        source = "pdf text"
    else:
        if rgb is None or engine() is None:
            return {"available": False, "reason": "Text reading is not available on this server.",
                    "statements": [], "header": None}
        lines = read_lines(rgb)
        source = "ocr"
    texts = [l["text"] for l in lines]
    header = parse_header(texts, today)
    statements = [match(t) for t in statement_lines(lines)]
    return {"available": True, "text_source": source, "engine": None if source != "ocr" else
            "RapidOCR 1.4.4 (PP-OCRv4, ONNX Runtime)", "lines_read": len(lines), "header": header,
            "statements": statements,
            "unmatched": sum(1 for s in statements if s["matched"] is None),
            "note": ("Each printed statement is the machine's opinion, shown with plain words where we have them. "
                     "Lines we do not recognise are shown as printed. Handwriting is not read.")}

