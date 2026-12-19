"""Read an uploaded ECG, in any supported format, into an `ECG` (see ecg.py).

Formats: WFDB (.hea with .dat/.mat, or a .zip), CSV/TSV/TXT (with or without a header row, either orientation),
JSON (several common shapes), NumPy .npy, EDF/EDF+, Apple Watch ECG export (CSV), and hospital exports: GE MUSE XML,
Philips ECG XML, HL7 aECG XML (hospital.py) and DICOM ECG waveforms (dicom_ecg.py). formats.py describes each one and
says what it was checked on.

Rules: nothing is guessed silently (every assumption goes into ecg.notes); a sampling rate is never invented except
for exact 10-second lengths, and then it is stated; personal fields in files (names, birth dates) are never kept.
"""
from __future__ import annotations

import csv
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .ecg import ECG, LEADS, ECGInputError, build, canonical_lead

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UNZIPPED_BYTES = 100 * 1024 * 1024
MAX_FILES = 60
TEN_SECOND_LENGTHS = {1000: 100, 2500: 250, 2570: 257, 3600: 360, 4000: 400, 5000: 500, 5120: 512, 10000: 1000}
HEADERLESS_ORDERS = {12: LEADS, 8: ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")}
_TIME_NAMES = re.compile(r"^(time|t|ms|msec|millis(econds)?|s|sec|secs|seconds|timestamp|sample|samples|index|idx|n|#)$", re.I)


def read_ecg(files: dict[str, bytes], fs: float | None = None, units: str | None = None) -> ECG:
    """files: {file name: bytes} as uploaded. fs/units: optional values given by the person."""
    if not files:
        raise ECGInputError("No file was uploaded.")
    if len(files) > MAX_FILES:
        raise ECGInputError(f"Too many files ({len(files)}); upload one ECG at a time.")
    total = sum(len(b) for b in files.values())
    if total > MAX_UPLOAD_BYTES:
        raise ECGInputError(f"The upload is {total / 1e6:.0f} MB; the limit is {MAX_UPLOAD_BYTES / 1e6:.0f} MB.")
    files = {Path(k).name: v for k, v in files.items()}
    if len(files) == 1 and next(iter(files)).lower().endswith(".zip"):
        files = _unzip(next(iter(files.values())))
    exts = {Path(n).suffix.lower() for n in files}
    if ".hea" in exts:
        return _read_wfdb(files, units)
    if len(files) != 1:
        raise ECGInputError("Several files were uploaded but none is a WFDB header (.hea). Upload one ECG file.")
    name, data = next(iter(files.items()))
    ext = Path(name).suffix.lower()
    if not data.strip():
        raise ECGInputError("The file is empty.")
    hospital = _hospital_reader(data, ext)
    if hospital:
        return _read_hospital(hospital, data)
    if ext == ".edf" or data[:8] == b"0       ":
        return _read_edf(data, units)
    if ext == ".npy" or data[:6] == b"\x93NUMPY":
        return _read_npy(data, fs, units)
    text = _decode(data)
    stripped = text.lstrip()
    if ext == ".json" or stripped[:1] in "[{":
        return _read_json(text, fs, units)
    if ext in (".csv", ".tsv", ".txt", "") or "," in text[:2000] or "\t" in text[:2000]:
        if re.search(r"^\s*sample rate\s*,", text[:3000], re.I | re.M):
            return _read_apple_watch(text)
        return _read_table(text, fs, units)
    raise ECGInputError(f"Unsupported file type '{ext}'. Use WFDB, CSV, JSON, NumPy (.npy), EDF, GE MUSE XML, Philips "
                        "ECG XML, HL7 aECG XML, DICOM or an Apple Watch export.")


# ----------------------------------------------------------------------------------------------- helpers

def _hospital_reader(data: bytes, ext: str) -> str | None:
    """'xml' or 'dicom' by what the file holds, whatever it is called; None for every other format."""
    from .dicom_ecg import looks_like_dicom
    from .xmltree import looks_like_xml

    if looks_like_xml(data):
        return "xml"
    if data[:8] != b"0       " and data[:6] != b"\x93NUMPY" and looks_like_dicom(data):
        return "dicom"
    if ext in (".xml", ".dcm"):
        raise ECGInputError("The file does not hold XML, whatever its name says." if ext == ".xml" else
                            "The file does not hold DICOM data, whatever its name says.")
    return None


def _read_hospital(kind: str, data: bytes) -> ECG:
    from .dicom_ecg import read_dicom
    from .hospital import read_xml

    if len(data) > MAX_UPLOAD_BYTES:  # out of a .zip, which may unpack to more
        raise ECGInputError(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        return read_xml(data) if kind == "xml" else read_dicom(data)
    except (ECGInputError, ImportError):  # a library missing on the server is not the file's fault
        raise
    except Exception:  # a broken file must never end as a server error, nor its content in a log
        raise ECGInputError("The file is damaged: its parts do not fit together.") from None


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = data.decode(enc)
            if "\x00" not in text[:1000]:
                return text
        except UnicodeDecodeError:
            continue
    raise ECGInputError("The file is not readable text.")


def _unzip(data: bytes) -> dict[str, bytes]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ECGInputError("The .zip file is damaged.") from None
    infos = [i for i in zf.infolist() if not i.is_dir() and not Path(i.filename).name.startswith((".", "__MACOSX"))]
    if len(infos) > MAX_FILES:
        raise ECGInputError(f"The .zip holds {len(infos)} files; upload one ECG at a time.")
    if sum(i.file_size for i in infos) > MAX_UNZIPPED_BYTES:
        raise ECGInputError("The .zip unpacks to more than 100 MB.")
    out = {}
    for i in infos:
        name = Path(i.filename).name
        if name in out:
            raise ECGInputError(f"The .zip holds two files named {name}.")
        out[name] = zf.read(i)
    if not out:
        raise ECGInputError("The .zip is empty.")
    return out


def _orient(arr: np.ndarray) -> np.ndarray:
    """Return [time, leads] from a 2-D array that may be [leads, time]."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        raise ECGInputError("The data is a single list of numbers; lead names or a 2-D layout are needed.")
    if arr.ndim != 2:
        raise ECGInputError(f"Expected a 2-D table of samples, got {arr.ndim} dimensions.")
    rows, cols = arr.shape
    if cols in HEADERLESS_ORDERS and rows > cols:
        return arr
    if rows in HEADERLESS_ORDERS and cols > rows:
        return arr.T
    raise ECGInputError(f"Expected 12 (or 8) leads as rows or columns, got a {rows} x {cols} table.")


def _infer_fs(n: int, fs: float | None, notes: list[str]) -> float:
    if fs:
        return float(fs)
    if n in TEN_SECOND_LENGTHS:
        f = TEN_SECOND_LENGTHS[n]
        notes.append(f"The sampling rate was not stated; {n} samples were taken as a 10-second recording at {f} Hz.")
        return float(f)
    raise ECGInputError("The file does not say its sampling rate. Enter it (for example 500 Hz) and upload again.")


def _columns_from_array(arr: np.ndarray, leads: list[str] | None, notes: list[str]) -> dict[str, np.ndarray]:
    if leads:
        if len(leads) != arr.shape[1]:
            raise ECGInputError(f"{len(leads)} lead names were given for {arr.shape[1]} channels.")
        return {name: arr[:, j] for j, name in enumerate(leads)}
    order = HEADERLESS_ORDERS.get(arr.shape[1])
    if order is None:
        raise ECGInputError("The channels have no names; add a header row with lead names (I, II, ..., V6).")
    notes.append(f"Channels had no names and were read in the standard order ({', '.join(order)}).")
    return {name: arr[:, j] for j, name in enumerate(order)}


# ----------------------------------------------------------------------------------------------- formats

def _read_wfdb(files: dict[str, bytes], units: str | None) -> ECG:
    from ..data.challenge import parse_comments
    from ..data.wfdb_lite import read_record

    heads = [n for n in files if n.lower().endswith(".hea")]
    if len(heads) != 1:
        raise ECGInputError("Upload exactly one WFDB record (one .hea file and its signal file).")
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files.items():
            (Path(tmp) / name).write_bytes(data)
        base = Path(tmp) / Path(heads[0]).stem
        head_text = (Path(tmp) / heads[0]).read_text(errors="ignore")
        needed = {ln.split()[0] for ln in head_text.splitlines()[1:] if ln.strip() and not ln.startswith("#")}
        missing = [f for f in needed if f not in files]
        if missing:
            raise ECGInputError(f"The header refers to {', '.join(sorted(missing))}, which was not uploaded.")
        try:
            sig, hdr = read_record(base)
        except ECGInputError:
            raise
        except Exception as e:
            raise ECGInputError(f"The WFDB record could not be read ({type(e).__name__}).") from None
        meta = parse_comments(Path(tmp) / heads[0])
    unit = units or _wfdb_unit(head_text)
    notes = []
    cols = {name: sig[:, j] for j, name in enumerate(hdr.leads)}
    sex = {"f": "f", "m": "m"}.get(meta["sex"] or "")
    age = meta["age"] if np.isfinite(meta["age"]) else None
    return build(cols, hdr.fs, "wfdb", unit, notes, age=age, sex=sex)


def _wfdb_unit(head_text: str) -> str:
    for ln in head_text.splitlines()[1:]:
        parts = ln.split()
        if len(parts) > 2 and "/" in parts[2]:
            return parts[2].split("/", 1)[1]
    return "mV"  # WFDB default


def _read_npy(data: bytes, fs, units) -> ECG:
    try:
        arr = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception:
        raise ECGInputError("The .npy file could not be read (pickled object arrays are not accepted).") from None
    notes: list[str] = []
    arr = _orient(arr)
    return build(_columns_from_array(arr, None, notes), _infer_fs(len(arr), fs, notes), "npy", units, notes)


_SIGNAL_KEYS = ("signal", "signals", "data", "ecg", "values", "samples", "waveform", "waveforms", "leads_data")
_FS_KEYS = ("fs", "sampling_rate", "sample_rate", "samplingrate", "samplerate", "frequency", "hz", "sampling_frequency")
_LEAD_KEYS = ("leads", "lead_names", "channels", "channel_names", "sig_name")
_UNIT_KEYS = ("units", "unit", "units_signal")


def _read_json(text: str, fs, units) -> ECG:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ECGInputError(f"The JSON is not valid (line {e.lineno}).") from None
    notes: list[str] = []
    if isinstance(obj, dict):
        low = {str(k).lower(): v for k, v in obj.items()}
        file_fs = next((low[k] for k in _FS_KEYS if k in low), None)
        file_units = next((low[k] for k in _UNIT_KEYS if k in low), None)
        if isinstance(file_units, list):
            file_units = file_units[0] if len(set(file_units)) == 1 else None
        lead_names = next((low[k] for k in _LEAD_KEYS if k in low and isinstance(low[k], list)), None)
        if lead_names and all(isinstance(x, list) for x in lead_names):
            lead_names = None  # "leads" holding the data itself
        f = float(fs or file_fs) if (fs or file_fs) else None
        u = units or file_units
        sig = next((low[k] for k in _SIGNAL_KEYS if k in low), None)
        if sig is None and "leads" in low and isinstance(low["leads"], (dict, list)) and not lead_names:
            sig = low["leads"]
        if sig is None:  # {"I": [...], "II": [...], ...}
            named = {k: v for k, v in obj.items() if canonical_lead(k) and isinstance(v, list)}
            if not named:
                raise ECGInputError("The JSON has no ECG samples (expected a 'signal' array or one array per lead).")
            n = len(next(iter(named.values())))
            return build(named, _infer_fs(n, f, notes), "json", u, notes)
        if isinstance(sig, dict):
            n = len(next(iter(sig.values())))
            return build(sig, _infer_fs(n, f, notes), "json", u, notes)
        arr = _orient(np.asarray(sig, dtype=np.float64))
        return build(_columns_from_array(arr, lead_names, notes), _infer_fs(len(arr), f, notes), "json", u, notes)
    if isinstance(obj, list):
        try:
            arr = _orient(np.asarray(obj, dtype=np.float64))
        except (ValueError, TypeError):
            raise ECGInputError("The JSON array is not a rectangular table of numbers.") from None
        return build(_columns_from_array(arr, None, notes), _infer_fs(len(arr), fs, notes), "json", units, notes)
    raise ECGInputError("The JSON does not hold ECG samples.")


def _read_table(text: str, fs, units) -> ECG:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 2:
        raise ECGInputError("The table has fewer than two rows.")
    sample = "\n".join(lines[:20])
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t| ").delimiter
    except csv.Error:
        delim = "," if "," in sample else ("\t" if "\t" in sample else None)
    split = (lambda s: s.split()) if delim in (None, " ") else (lambda s: [c.strip() for c in s.split(delim)])
    rows = [split(ln) for ln in lines]
    decimal_comma = delim == ";" and any("," in c for c in rows[-1])
    num = lambda c: float(c.replace(",", ".")) if decimal_comma else float(c)

    def numeric(row):
        try:
            [num(c) for c in row if c != ""]
            return True
        except ValueError:
            return False

    header = None if numeric(rows[0]) else rows[0]
    body = rows[1:] if header else rows
    width = len(body[0])
    if any(len(r) != width for r in body):
        raise ECGInputError("Rows have different numbers of columns.")
    try:
        arr = np.array([[num(c) if c != "" else np.nan for c in r] for r in body], dtype=np.float64)
    except ValueError:
        raise ECGInputError("Some values in the table are not numbers.") from None
    notes: list[str] = []
    f = float(fs) if fs else None
    if header:
        if len(header) != width:
            raise ECGInputError("The header row and the data have different numbers of columns.")
        cols, time_col = {}, None
        for j, name in enumerate(header):
            if _TIME_NAMES.match(name.strip()) and time_col is None:
                time_col = (name.strip().lower(), arr[:, j])
            else:
                cols[name] = arr[:, j]
        if time_col and f is None:
            f = _fs_from_time(*time_col)
            if f:
                notes.append(f"The sampling rate ({f:g} Hz) was read from the '{time_col[0]}' column.")
        return build(cols, _infer_fs(len(arr), f, notes), "csv", units, notes)
    arr = _orient(arr)
    return build(_columns_from_array(arr, None, notes), _infer_fs(len(arr), f, notes), "csv", units, notes)


def _fs_from_time(name: str, t: np.ndarray) -> float | None:
    if name in ("sample", "samples", "index", "idx", "n", "#"):
        return None
    d = np.diff(t[np.isfinite(t)])
    if len(d) < 10 or np.median(d) <= 0 or np.std(d) > 0.05 * np.median(d):
        return None
    step = np.median(d)
    seconds = step / 1000 if name.startswith("ms") or name.startswith("milli") else step
    return float(round(1.0 / seconds, 3))


def _read_apple_watch(text: str) -> ECG:
    """Apple Health ECG export: key,value lines (Name, Date of Birth, ..., Sample Rate, Lead, Unit), then samples.

    Name and date of birth are personal and are never stored; only rate, lead, unit and samples are read.
    """
    fs = unit = lead = None
    values = []
    for ln in text.splitlines():
        s = ln.strip().strip(",")
        if not s:
            continue
        key, _, val = s.partition(",")
        k = key.strip().lower()
        if k == "sample rate":
            m = re.search(r"[\d.]+", val)
            fs = float(m.group()) if m else None
        elif k == "unit":
            unit = val.strip()
        elif k == "lead":
            lead = val.strip()
        else:
            try:
                values.append(float(s.replace(",", ".") if s.count(",") == 1 and "." not in s else key))
            except ValueError:
                continue
    if not fs:
        raise ECGInputError("The Apple Watch file has no sample rate line.")
    if not values:
        raise ECGInputError("The Apple Watch file holds no samples.")
    name = canonical_lead(lead or "Lead I") or "I"
    notes = ["Apple Watch records one lead (lead I); only single-lead results are possible."]
    return build({name: np.asarray(values)}, fs, "apple-watch", unit or "uV", notes, derive_limb=False)


def _read_edf(data: bytes, units) -> ECG:
    """EDF/EDF+ (int16). Each signal's physical value = (digital - dmin) * (pmax - pmin) / (dmax - dmin) + pmin."""
    try:
        h = data[:256].decode("ascii")
        ns = int(h[252:256])
        nrec = int(h[236:244])
        dur = float(h[244:252])
        hb = int(h[184:192])
        sh = data[256 : 256 + ns * 256].decode("ascii")
    except (ValueError, UnicodeDecodeError):
        raise ECGInputError("The EDF header could not be read.") from None
    field = lambda off, width, i: sh[ns * off + width * i : ns * off + width * (i + 1)].strip()
    labels = [field(0, 16, i) for i in range(ns)]
    physdim = [field(96, 8, i) for i in range(ns)]
    pmin = [float(field(104, 8, i)) for i in range(ns)]
    pmax = [float(field(112, 8, i)) for i in range(ns)]
    dmin = [float(field(120, 8, i)) for i in range(ns)]
    dmax = [float(field(128, 8, i)) for i in range(ns)]
    spr = [int(field(216, 8, i)) for i in range(ns)]
    if nrec <= 0 or dur <= 0:
        raise ECGInputError("The EDF file has no data records.")
    raw = np.frombuffer(data[hb:], dtype="<i2")
    per_rec = sum(spr)
    if raw.size < per_rec * nrec:
        nrec = raw.size // per_rec
        if nrec == 0:
            raise ECGInputError("The EDF file is cut short.")
    raw = raw[: per_rec * nrec].reshape(nrec, per_rec)
    cols, rates, unit_set, off, skipped = {}, set(), set(), 0, []
    for i in range(ns):
        chunk = raw[:, off : off + spr[i]].ravel().astype(np.float64)
        off += spr[i]
        if labels[i].lower().startswith("edf annotations"):
            continue
        if canonical_lead(labels[i]) is None:
            skipped.append(labels[i])
            continue
        span = (dmax[i] - dmin[i]) or 1.0
        cols[labels[i]] = (chunk - dmin[i]) * (pmax[i] - pmin[i]) / span + pmin[i]
        rates.add(spr[i] / dur)
        unit_set.add(physdim[i])
    if not cols:
        raise ECGInputError("The EDF file has no channels named like ECG leads.")
    if len(rates) != 1:
        raise ECGInputError("The ECG channels in the EDF file use different sampling rates.")
    unit = units or (unit_set.pop() if len(unit_set) == 1 else None)
    notes = [f"Ignored channels that are not standard ECG leads: {', '.join(skipped[:6])}."] if skipped else []
    return build(cols, rates.pop(), "edf", unit, notes)
