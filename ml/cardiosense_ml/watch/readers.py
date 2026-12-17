"""Read watch ECG exports into strips: Apple Health (export.zip or its electrocardiograms/*.csv) and watch PDFs.

Apple Health export (format source: the files the Health app writes, "Export All Health Data" -> export.zip ->
apple_health_export/electrocardiograms/ecg_YYYY-MM-DD[_N].csv; layout as in published examples and our existing
reader, io/readers.py). Each CSV, English locale:

    Name,<name>                                  personal: never read
    Date of Birth,"<date>"                       personal: never read
    Recorded Date,2026-12-01 10:00:00 +0530
    Classification,Sinus Rhythm                  the watch's own label (see LABEL_KINDS)
    Symptoms,
    Software Version,2                           ECG app version (1 or 2): its limits differ (explain.py)
    Device,"Watch7,1"
    Sample Rate,512 hertz
    <blank>
    Lead,Lead I
    Unit,µV
    <blank>
    -41.0919                                     one sample per line (in some locales "-41,0919", quoted or not)

Keys are translated in other locales; the samples and the sample-rate line ("... hertz"/"Hz") are found without
them, and a label that cannot be read is left empty with a note. Strips come back sorted by recording time.

Watch PDFs (Apple, Kardia, Samsung, Withings, Fitbit) go to watch/pdf.py.
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ..io.ecg import ECGInputError

MAX_STRIPS = 200
MAX_MEMBER_BYTES = 5 * 1024 * 1024        # one 30 s strip at 512 Hz is about 150 kB of text
MAX_ZIP_TOTAL_BYTES = 200 * 1024 * 1024    # what we unpack from one zip (only the ECG files are unpacked)
MIN_SECONDS = 5.0

# the watch's label -> one of these kinds; ordered checks (an "Inconclusive High Heart Rate" is high_rate)
LABEL_KINDS = ("sinus", "af", "high_rate", "low_rate", "poor_recording", "inconclusive", "unclassified", "other",
               "unknown")
CLASSIFIED = ("sinus", "af")


def label_kind(text: str | None) -> str:
    t = (text or "").strip().lower()
    if not t or t in ("not set", "notset", "unrecognized", "none"):
        return "unknown"
    if "fibrillation" in t or "afib" in t or re.search(r"\baf\b", t):
        return "af"
    if "high heart rate" in t or re.search(r"(heart rate|hr) (over|above) \d+", t) or "tachycardia" in t:
        return "high_rate"
    if "low heart rate" in t or re.search(r"(heart rate|hr) (under|below) \d+", t) or "bradycardia" in t:
        return "low_rate"
    if "poor" in t or "unreadable" in t or "too short" in t:
        return "poor_recording"
    if "sinus" in t or t in ("normal", "normal sinus rhythm"):
        return "sinus"
    if "inconclusive" in t:
        return "inconclusive"
    if "unclassified" in t or "no analysis" in t:
        return "unclassified"
    return "other"


@dataclass
class WatchStrip:
    signal: np.ndarray                 # one lead, mV
    fs: float
    vendor: str                        # apple / kardia / samsung / withings / fitbit / unknown
    file: str
    label: str | None = None           # the watch's own words
    recorded: str | None = None        # ISO 8601 with offset when the file gives one
    lead: str = "I"
    software_version: str | None = None
    device: str | None = None
    source: str = "csv"                # csv / pdf-vector
    notes: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return label_kind(self.label)

    @property
    def seconds(self) -> float:
        return len(self.signal) / self.fs


def _number(s: str) -> float | None:
    s = s.strip().strip('"').strip().replace("−", "-")
    if re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", s):
        return float(s)
    if re.fullmatch(r"[-+]?\d+,\d+", s):  # decimal comma (some locales)
        return float(s.replace(",", "."))
    return None


def _date(value: str) -> tuple[str | None, str | None]:
    v = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(v, fmt).isoformat(), None
        except ValueError:
            continue
    return None, "The recording date could not be read."


def parse_apple_csv(text: str, file: str = "ecg.csv") -> WatchStrip:
    """One Apple Health ECG CSV -> WatchStrip. Raises ECGInputError with a plain message."""
    meta: dict[str, str] = {}
    values: list[float] = []
    fs = None
    notes: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        v = _number(line)
        if v is not None:
            values.append(v)
            continue
        if values:  # text after the samples: ignore
            continue
        try:
            row = next(csv.reader([line]))
        except Exception:
            continue
        if not row:
            continue
        key = row[0].strip().lower()
        val = ",".join(row[1:]).strip()
        if key in ("name", "date of birth"):  # personal: never kept
            continue
        if re.search(r"\b(hertz|hz)\b", val, re.I):
            m = re.search(r"[\d.,]+", val)
            fs = float(m.group().replace(",", ".")) if m else None
            continue
        meta[key] = val
    if not fs:
        raise ECGInputError("This file has no sample rate line, so it is not an Apple Watch ECG.")
    if not values:
        raise ECGInputError("This Apple Watch ECG holds no samples.")
    unit = meta.get("unit", "µV").lower()
    scale = 1.0 if unit in ("mv", "millivolt", "millivolts") else 1e-3  # Apple writes µV
    if unit not in ("mv", "millivolt", "millivolts", "µv", "μv", "uv", "microvolts"):
        notes.append(f"Unit '{meta.get('unit')}' was read as microvolts (Apple's unit).")
    recorded, why = _date(meta["recorded date"]) if "recorded date" in meta else (None, "The file has no recording date.")
    if why:
        notes.append(why)
    label = meta.get("classification")
    if label is None:
        notes.append("The watch's own label could not be read (a translated export?).")
    lead = meta.get("lead", "Lead I")
    lead = "I" if lead.lower().replace(" ", "") in ("leadi", "i") else lead
    sig = np.asarray(values, np.float64) * scale
    if len(sig) / fs < MIN_SECONDS:
        raise ECGInputError(f"This recording is {len(sig) / fs:.1f} s long; at least {MIN_SECONDS:g} s is needed.")
    return WatchStrip(signal=sig, fs=float(fs), vendor="apple", file=file, label=label or None, recorded=recorded,
                      lead=lead, software_version=meta.get("software version") or None,
                      device=meta.get("device") or None, source="csv", notes=notes)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = data.decode(enc)
            if "\x00" not in text[:1000]:
                return text
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _is_ecg_member(name: str) -> bool:
    p = Path(name)
    if p.name.startswith((".", "__MACOSX")) or "__MACOSX" in p.parts:
        return False
    return p.suffix.lower() in (".csv", ".pdf")


def _read_one(name: str, data: bytes) -> WatchStrip:
    ext = Path(name).suffix.lower()
    if ext == ".pdf" or data[:5] == b"%PDF-":
        from .pdf import read_watch_pdf

        return read_watch_pdf(data, Path(name).name)
    if ext in (".csv", ".txt", ""):
        return parse_apple_csv(_decode(data), Path(name).name)
    raise ECGInputError(f"'{Path(name).name}' is not a watch ECG (expected an Apple Health export, its "
                        "electrocardiograms CSVs, or a watch ECG PDF).")


def read_watch_files(files: dict[str, bytes]) -> tuple[list[WatchStrip], list[dict]]:
    """{upload name: bytes} -> (strips sorted by recording time, [{"file", "error"}] for files that could not be read).

    A zip (the whole Apple Health export.zip, or any zip of CSVs/PDFs) is opened and only its ECG files are read:
    apple_health_export/electrocardiograms/*.csv (and PDFs); export.xml and the rest are never unpacked."""
    strips: list[WatchStrip] = []
    errors: list[dict] = []
    total_unzipped = 0
    for upload, data in files.items():
        if Path(upload).suffix.lower() == ".zip" or data[:4] == b"PK\x03\x04":
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
            except zipfile.BadZipFile:
                errors.append({"file": Path(upload).name, "error": "The .zip file is damaged."})
                continue
            members = [i for i in zf.infolist() if not i.is_dir() and _is_ecg_member(i.filename)]
            ecg_dir = [i for i in members if "electrocardiograms" in Path(i.filename).parts]
            if ecg_dir:  # an Apple Health export: only its ECG folder
                members = ecg_dir
            if not members:
                errors.append({"file": Path(upload).name, "error": "The .zip holds no watch ECGs (no electrocardiograms "
                                                                   "folder, CSV or PDF files)."})
                continue
            for info in members:
                label = f"{Path(upload).name}/{Path(info.filename).name}"
                if info.file_size > MAX_MEMBER_BYTES:
                    errors.append({"file": label, "error": f"Larger than {MAX_MEMBER_BYTES // 2**20} MB unpacked: not a "
                                                           "watch ECG."})
                    continue
                total_unzipped += info.file_size
                if total_unzipped > MAX_ZIP_TOTAL_BYTES or len(strips) >= MAX_STRIPS:
                    errors.append({"file": label, "error": f"Not read: at most {MAX_STRIPS} strips per upload."})
                    continue
                try:
                    with zf.open(info) as fh:
                        body = fh.read(MAX_MEMBER_BYTES + 1)
                    if len(body) > MAX_MEMBER_BYTES:  # the size in the zip directory lied
                        raise ECGInputError("Larger than stated in the zip: not read.")
                    s = _read_one(info.filename, body)
                    s.file = label
                    strips.append(s)
                except ECGInputError as e:
                    errors.append({"file": label, "error": str(e)})
                except Exception:
                    errors.append({"file": label, "error": "This file could not be read."})
            continue
        if len(strips) >= MAX_STRIPS:
            errors.append({"file": Path(upload).name, "error": f"Not read: at most {MAX_STRIPS} strips per upload."})
            continue
        try:
            strips.append(_read_one(upload, data))
        except ECGInputError as e:
            errors.append({"file": Path(upload).name, "error": str(e)})
        except Exception:
            errors.append({"file": Path(upload).name, "error": "This file could not be read."})
    strips.sort(key=lambda s: (s.recorded is None, _sort_key(s.recorded), s.file))
    return strips, errors


def _sort_key(iso: str | None) -> float:
    if not iso:
        return 0.0
    try:
        d = datetime.fromisoformat(iso)
        return d.timestamp() if d.tzinfo else d.replace(tzinfo=None).timestamp()
    except ValueError:
        return 0.0
