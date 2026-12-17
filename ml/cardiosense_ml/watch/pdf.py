"""Read the tracing of a watch ECG PDF from its vector paths (no PDF library: the standard library and NumPy only).

Watch apps (Apple Health, Kardia, Samsung Health Monitor, Withings, Fitbit) export a 30 s single-lead strip as a PDF:
the tracing is printed in rows (Apple: three 10 s rows) on ECG paper at 25 mm/s and 10 mm/mV, drawn as vector
line paths over a grid. When the tracing is a vector path, the samples can be read back exactly, without image
digitising: this module walks the page content streams (FlateDecode / ASCII85 / uncompressed), follows the
transformation matrix (q, Q, cm), collects stroked paths (m, l, c, v, y, h, re), and keeps the long left-to-right
polylines as the tracing.

Scale: the grid's small squares (1 mm) are measured from the grid lines when they are drawn as lines; otherwise the
page is taken as printed at true size (1 mm = 72 / 25.4 pt) and a note says so. Paper speed and gain are read from the
page text ("25 mm/s", "10 mm/mV") when it can be read, else the standard 25 mm/s and 10 mm/mV are assumed and noted.

Honest limits (no real watch PDFs were available while building this; the format is built from published
descriptions and tested on synthetic PDFs made the same way):
  * a PDF whose tracing is a picture (scanned, or an app that rasterises) is "not supported yet";
  * encrypted PDFs are refused;
  * a multi-lead PDF (Kardia 6L: six leads) is refused when its text names the extra leads, as rows would mix leads;
  * text drawn with embedded subset fonts often cannot be decoded, so the watch's label and date may be missing.
"""
from __future__ import annotations

import base64
import re
import zlib

import numpy as np

from ..io.ecg import ECGInputError
from .readers import WatchStrip

PT_PER_MM = 72 / 25.4
OUT_FS = 512.0
MIN_POINTS = 60          # a tracing row holds hundreds of points; grid and text paths a handful
VENDORS = (("apple", (b"Apple", b"iPhone", b"Apple Watch")), ("kardia", (b"AliveCor", b"Kardia")),
           ("samsung", (b"Samsung",)), ("withings", (b"Withings", b"ScanWatch")),
           ("fitbit", (b"Fitbit", b"Google")))
LABELS = ("Atrial Fibrillation", "Possible Atrial Fibrillation", "Possible AFib", "AFib", "Sinus Rhythm",
          "Normal Sinus Rhythm", "Inconclusive", "Poor Recording", "Unclassified", "Unreadable",
          "High Heart Rate", "Low Heart Rate", "Heart Rate Over 120", "Heart Rate Over 150", "Heart Rate Under 50",
          "Bradycardia", "Tachycardia", "Normal")
NOT_SUPPORTED = ("Not supported yet: this PDF holds no vector tracing (the tracing is probably a picture). Upload the "
                 "Apple Health export, or a photo of the strip once photo reading is available.")


# ------------------------------------------------------------------------------------------------- PDF plumbing

def _streams(data: bytes) -> list[tuple[bytes, bytes]]:
    """(dictionary, decoded bytes) of every stream object that decodes."""
    out = []
    for m in re.finditer(rb"stream\r?\n", data):
        start = m.end()
        head = data[max(0, m.start() - 2000):m.start()]
        k = head.rfind(b"obj")
        if k < 0 or head.rstrip()[-2:] != b">>":
            continue
        d = head[k + 3:]
        ln = re.search(rb"/Length\s+(\d+)(\s+\d+\s+R)?", d)
        end = start + int(ln.group(1)) if ln and not ln.group(2) else -1
        if end < 0 or data[end:end + 20].lstrip()[:9] != b"endstream":
            end = data.find(b"endstream", start)
            if end < 0:
                continue
        raw = data[start:end].rstrip(b"\r\n") if not ln or ln.group(2) else data[start:end]
        try:
            out.append((d, _decode(d, raw)))
        except Exception:
            continue
    return out


def _decode(d: bytes, raw: bytes) -> bytes:
    filters = re.findall(rb"/(FlateDecode|Fl|ASCII85Decode|A85|ASCIIHexDecode|AHx|DCTDecode|JPXDecode|CCITTFaxDecode"
                         rb"|LZWDecode|RunLengthDecode|JBIG2Decode)", d.split(b"/DecodeParms")[0])
    for f in filters:
        if f in (b"FlateDecode", b"Fl"):
            raw = zlib.decompressobj().decompress(raw)
        elif f in (b"ASCII85Decode", b"A85"):
            s = raw.strip()
            s = s[2:] if s.startswith(b"<~") else s
            raw = base64.a85decode(s if s.endswith(b"~>") else s + b"~>", adobe=True)
        elif f in (b"ASCIIHexDecode", b"AHx"):
            s = re.sub(rb"\s", b"", raw).rstrip(b">")
            raw = bytes.fromhex((s + b"0" * (len(s) % 2)).decode())
        else:
            raise ValueError("unsupported filter")
    return raw


_TOKEN = re.compile(rb"\s*(?:(%[^\r\n]*)|(\()|(<<|>>|\[|\]|\{|\})|(<[0-9A-Fa-f\s]*>)|(/[^\s/\[\]()<>{}%]*)|"
                    rb"([-+]?(?:\d+\.?\d*|\.\d+))|([A-Za-z'\"*]+[0-9]?\*?))")


def _literal(s: bytes, i: int) -> tuple[bytes, int]:
    """A (...) string starting after its "(" at i: (bytes, index after the closing ")")."""
    out, depth = bytearray(), 1
    esc = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
    while i < len(s):
        c = s[i:i + 1]
        if c == b"\\":
            n = s[i + 1:i + 2]
            if n in esc:
                out += esc[n]
                i += 2
            elif n.isdigit():
                m = re.match(rb"[0-7]{1,3}", s[i + 1:i + 4])
                out.append(int(m.group(), 8) & 255)
                i += 1 + len(m.group())
            else:
                out += n
                i += 2
            continue
        if c == b"(":
            depth += 1
        elif c == b")":
            depth -= 1
            if depth == 0:
                return bytes(out), i + 1
        out += c
        i += 1
    return bytes(out), i


def _tokens(s: bytes):
    i = 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if not m or m.end() == i:
            i += 1
            continue
        i = m.end()
        if m.group(1):
            continue
        if m.group(2):
            text, i = _literal(s, i)
            yield ("str", text)
        elif m.group(3):
            yield ("punct", m.group(3))
        elif m.group(4):
            h = re.sub(rb"\s", b"", m.group(4)[1:-1])
            yield ("str", bytes.fromhex((h + b"0" * (len(h) % 2)).decode()))
        elif m.group(5):
            yield ("name", m.group(5))
        elif m.group(6):
            yield ("num", float(m.group(6)))
        elif m.group(7):
            yield ("op", m.group(7))
            if m.group(7) == b"BI":  # inline image: skip its data
                e = s.find(b"EI", i)
                i = len(s) if e < 0 else e + 2


def _mul(a, b):
    """PDF matrices [a b c d e f]: a then b."""
    return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3], a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]]


def _paths(content: bytes) -> tuple[list[dict], list[str]]:
    """Stroked subpaths (device points, colour, width) and text strings shown, in drawing order."""
    ctm, stack = [1.0, 0, 0, 1.0, 0, 0], []
    gray = 0.0
    width = 1.0
    operands: list = []
    subpaths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    out, texts = [], []
    T = lambda x, y: (ctm[0] * x + ctm[2] * y + ctm[4], ctm[1] * x + ctm[3] * y + ctm[5])
    nums = lambda k: [v for t, v in operands[-k:]] if len(operands) >= k and all(t == "num" for t, _ in operands[-k:]) else None
    for kind, val in _tokens(content):
        if kind != "op":
            if kind == "punct" and val in (b"[", b"]"):
                continue
            operands.append((kind, val))
            continue
        op = val
        if op == b"q":
            stack.append((list(ctm), gray, width))
        elif op == b"Q":
            if stack:
                ctm, gray, width = stack.pop()
        elif op == b"cm" and nums(6):
            ctm = _mul(nums(6), ctm)
        elif op == b"w" and nums(1):
            width = nums(1)[0]
        elif op in (b"G", b"g") and nums(1):
            if op == b"G":
                gray = nums(1)[0]
        elif op == b"RG" and nums(3):
            r, g, b_ = nums(3)
            gray = 0.299 * r + 0.587 * g + 0.114 * b_
        elif op == b"K" and nums(4):
            c, m_, y_, k = nums(4)
            gray = 1 - min(1, 0.3 * c + 0.59 * m_ + 0.11 * y_ + k)
        elif op == b"m" and nums(2):
            if len(cur) > 1:
                subpaths.append(cur)
            cur = [T(*nums(2))]
        elif op == b"l" and nums(2):
            cur.append(T(*nums(2)))
        elif op in (b"c",) and nums(6):
            cur.append(T(*nums(6)[4:]))
        elif op in (b"v", b"y") and nums(4):
            cur.append(T(*nums(4)[2:]))
        elif op == b"h":
            if cur:
                cur.append(cur[0])
        elif op == b"re" and nums(4):
            x, y, w, h = nums(4)
            if len(cur) > 1:
                subpaths.append(cur)
            subpaths.append([T(x, y), T(x + w, y), T(x + w, y + h), T(x, y + h), T(x, y)])
            cur = []
        elif op in (b"S", b"s", b"B", b"B*", b"b", b"b*", b"f", b"F", b"f*", b"n"):
            if len(cur) > 1:
                subpaths.append(cur)
            if op in (b"S", b"s", b"B", b"B*", b"b", b"b*"):
                scale = (abs(ctm[0] * ctm[3] - ctm[1] * ctm[2])) ** 0.5
                out += [{"pts": p, "gray": gray, "width": width * scale} for p in subpaths]
            subpaths, cur = [], []
        elif op in (b"Tj", b"'", b'"'):
            s = [v for t, v in operands if t == "str"]
            if s:
                texts.append(s[-1].decode("latin-1"))
        elif op == b"TJ":
            texts.append("".join(v.decode("latin-1") for t, v in operands if t == "str"))
        operands = []
    return out, texts


# ------------------------------------------------------------------------------------------------- the tracing

def _chains(paths: list[dict], tol: float = 0.05) -> list[np.ndarray]:
    """Join subpaths that continue each other (some apps draw a tracing as many short segments)."""
    chains: list[list[tuple[float, float]]] = []
    for p in paths:
        pts = p["pts"]
        if chains and abs(chains[-1][-1][0] - pts[0][0]) <= tol and abs(chains[-1][-1][1] - pts[0][1]) <= tol:
            chains[-1].extend(pts[1:])
        else:
            chains.append(list(pts))
    return [np.asarray(c, float) for c in chains]


def _is_tracing(c: np.ndarray) -> bool:
    if len(c) < MIN_POINTS:
        return False
    dx = np.diff(c[:, 0])
    return np.mean(dx >= -1e-6) > 0.97 and np.ptp(c[:, 0]) > 20 * PT_PER_MM and np.ptp(c[:, 1]) > 0.5


def _grid_mm(paths: list[dict]) -> float | None:
    """The page length of 1 mm, from evenly spaced vertical grid lines (small squares 1 mm, large 5 mm)."""
    xs = []
    for p in paths:
        pts = np.asarray(p["pts"], float)
        if len(pts) == 2 and abs(pts[0, 0] - pts[1, 0]) < 1e-3 and abs(pts[0, 1] - pts[1, 1]) > 5:
            xs.append(round(float(pts[0, 0]), 3))
    xs = np.unique(xs)
    if len(xs) < 10:
        return None
    d = np.diff(xs)
    d = d[d > 0.2]
    if not len(d):
        return None
    small = float(np.median(d))
    span = float(xs[-1] - xs[0])  # over the whole grid: far more precise than one spacing (coordinates are rounded)
    small = span / max(1, round(span / small))
    # the smallest spacing that repeats is 1 mm if a spacing 5x as large also exists among line pairs, else 5 mm lines
    # only (no small squares drawn): assume each is 5 mm
    if np.mean(np.abs(d - small) < 0.1 * small) > 0.6:
        has_major = any(abs(x2 - x1 - 5 * small) < 0.2 * small for x1, x2 in zip(xs, xs[5:]))
        return small if has_major and small < 4 * PT_PER_MM else small / 5
    return None


def _speed_gain(texts: list[str]) -> tuple[float, float, list[str]]:
    joined = " ".join(texts)
    notes = []
    sp = re.search(r"(\d+(?:[.,]\d+)?)\s*mm/s", joined)
    gn = re.search(r"(\d+(?:[.,]\d+)?)\s*mm/mV", joined)
    speed = float(sp.group(1).replace(",", ".")) if sp else 25.0
    gain = float(gn.group(1).replace(",", ".")) if gn else 10.0
    if not sp or not gn:
        notes.append("Paper speed and gain were not readable on the PDF; the standard 25 mm/s and 10 mm/mV were "
                     "assumed.")
    return speed, gain, notes


def read_watch_pdf(data: bytes, file: str = "ecg.pdf") -> WatchStrip:
    if not data.startswith(b"%PDF-"):
        raise ECGInputError(f"'{file}' is not a PDF.")
    if re.search(rb"/Encrypt\s", data):
        raise ECGInputError("Not supported yet: this PDF is encrypted.")
    streams = _streams(data)
    all_paths, texts = [], []
    blob = data
    for d, body in streams:
        if re.search(rb"/Subtype\s*/Image|/Type\s*/XRef", d):
            continue
        blob += body
        if re.search(rb"/Type\s*/ObjStm|/Type\s*/Metadata", d):
            continue
        p, t = _paths(body)
        all_paths += p
        texts += t
    vendor = next((v for v, keys in VENDORS if any(k in blob for k in keys)), "unknown")
    text = " ".join(texts)
    if re.search(r"\b(Lead II|Lead III|aVR|aVL|aVF)\b", text):
        raise ECGInputError("Not supported yet: this PDF shows several leads (for example a 6-lead Kardia "
                            "recording); only single-lead watch strips can be read from PDFs.")
    rows = [c for c in _chains(all_paths) if _is_tracing(c)]
    if not rows:
        raise ECGInputError(NOT_SUPPORTED)
    notes: list[str] = []
    mm = _grid_mm(all_paths)
    if mm is None:
        mm = PT_PER_MM
        notes.append("The ECG grid could not be measured; the PDF was taken as printed at true size.")
    speed, gain, sg_notes = _speed_gain(texts)
    notes += sg_notes
    rows.sort(key=lambda c: -float(np.median(c[:, 1])))  # top row first
    parts = []
    for c in rows:
        order = np.argsort(c[:, 0], kind="stable")
        x, y = c[order, 0], c[order, 1]
        ux, inv = np.unique(np.round(x, 4), return_inverse=True)
        uy = np.bincount(inv, weights=y) / np.bincount(inv)
        t = (ux - ux[0]) / (mm * speed)
        n = int(round(t[-1] * OUT_FS)) + 1
        mv = (np.interp(np.arange(n) / OUT_FS, t, uy) - np.median(uy)) / (mm * gain)
        parts.append(mv)
    sig = np.concatenate(parts)
    if len(rows) > 1:
        notes.append(f"Read from {len(rows)} rows of the printout, joined in reading order.")
    notes.append(f"Read from the PDF's vector tracing and resampled to {OUT_FS:g} Hz.")
    label = next((lab for lab in LABELS if re.search(rf"\b{re.escape(lab)}\b", text, re.I)), None)
    if label is None:
        notes.append("The watch's own label could not be read from this PDF.")
    m = re.search(r"(\d{4}-\d{2}-\d{2})[ T,]+(\d{1,2}:\d{2}(?::\d{2})?)", text)
    recorded = None
    if m:
        hhmmss = m.group(2) if m.group(2).count(":") == 2 else m.group(2) + ":00"
        recorded = f"{m.group(1)}T{hhmmss.zfill(8)}"
    else:
        notes.append("The recording date could not be read from this PDF.")
    if len(sig) / OUT_FS < 5:
        raise ECGInputError("The tracing in this PDF is shorter than 5 s.")
    return WatchStrip(signal=sig, fs=OUT_FS, vendor=vendor, file=file, label=label, recorded=recorded, lead="I",
                      source="pdf-vector", notes=notes)
