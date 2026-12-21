"""DICOM ECG waveforms (12-lead ECG, General ECG and the other waveform classes that carry ECG leads).

Read with pydicom (MIT licence, pure Python). Only the elements in _WANTED and the parts of the waveform named below
are ever decoded: names, identifiers, private elements, annotations and the machine's report are never looked at, and
the birth date is used only if no age is stated. The file is untrusted, so the number of elements read is capped.

Value in the channel's unit = stored sample * sensitivity * correction factor + baseline (DICOM PS3.3 C.10.9).
"""
from __future__ import annotations

import io
import logging
import re
import warnings

import numpy as np

from .ecg import ECG, ECGInputError, build
from .hospital import (MAX_CHANNELS, MAX_LEAD_SAMPLES, MAX_TOTAL_SAMPLES, PER_MV, PER_YEAR, TOO_LONG, add_lead,
                       age_between, age_years, left_out, number, parse_date, sex_of)

MAX_READS = 100_000  # element headers and values; a 12-lead ECG with a full report needs a few thousand
MAX_SKEW_MS = 10.0
# transfer syntax: (implicit value types, byte order)
_PLAIN = {"1.2.840.10008.1.2": (True, "<"), "1.2.840.10008.1.2.1": (False, "<"), "1.2.840.10008.1.2.2": (False, ">")}
_DEFLATED = b"1.2.840.10008.1.2.1.99"
_WANTED = ["SOPClassUID", "WaveformSequence", "PatientAge", "PatientBirthDate", "PatientSex", "AcquisitionDateTime",
           "AcquisitionDate", "ContentDate", "StudyDate"]
_OTHER_CLASSES = {  # what may be sent by mistake, in words
    "1.2.840.10008.5.1.4.1.1.104.": "a document (such as a PDF report)",
    "1.2.840.10008.5.1.4.1.1.7": "a picture",
    "1.2.840.10008.5.1.4.1.1.88.": "a written report",
}
# SCP-ECG and IEEE 11073 (MDC) number the leads alike: "5.6.3-9-61" and "2:61" are both lead III
_LEAD_NUMBER = {"1": "I", "2": "II", "3": "V1", "4": "V2", "5": "V3", "6": "V4", "7": "V5", "8": "V6",
                "61": "III", "62": "aVR", "63": "aVL", "64": "aVF", "65": "-aVR"}
_LEAD_WORDS = re.compile(r"(?:ECG\s+)?(?:Lead\s+)?(-?aV[RLF]|I{1,3}|V[1-6])(?![A-Za-z0-9-])", re.I)
_WORD_LEAD = {x.lower(): x for x in _LEAD_NUMBER.values()}
_SAMPLE = {("SB", 8): "i1", ("UB", 8): "u1", ("SS", 16): "i2", ("US", 16): "u2", ("SL", 32): "i4", ("UL", 32): "u4"}

# pydicom may quote what it finds in a file when it warns; nothing from an upload may reach a log
logging.getLogger("pydicom").addFilter(lambda record: False)
warnings.filterwarnings("ignore", module=r"pydicom(\.|$)")


def looks_like_dicom(data: bytes) -> bool:
    """The DICM mark after the 128-byte preamble, or a file that starts straight with the DICOM header group."""
    return data[128:132] == b"DICM" or (data[:4] == b"\x02\x00\x00\x00" and data[4:6] == b"UL")


_TOO_MANY = "The DICOM file has far more elements than an ECG file should."


class _Counted(io.BytesIO):
    """A file that refuses to be read more than a set number of times (counted over all nested parts of an upload)."""

    def __init__(self, data: bytes, used: list[int]):
        super().__init__(data)
        self.used = used

    def read(self, *a):
        self.used[0] += 1
        if self.used[0] > MAX_READS:
            raise ECGInputError(_TOO_MANY)
        return super().read(*a)


def read_dicom(data: bytes) -> ECG:
    import pydicom
    from pydicom import config

    config.settings.reading_validation_mode = config.IGNORE  # its checks are of text, and quote it
    if _DEFLATED in data:  # the library inflates without a size limit
        raise ECGInputError("This DICOM file is compressed as a whole (deflated), which this reader does not take. "
                            "Export it uncompressed.")
    used = [0]
    try:
        return _read(pydicom.dcmread(_Counted(data, used), force=True, specific_tags=_WANTED), used)
    except ECGInputError:
        raise
    except Exception:  # the library raises many kinds of error on broken files, some quoting the file
        raise ECGInputError(_TOO_MANY if used[0] > MAX_READS else  # its own error may replace ours
                            "The DICOM file is damaged or cut short.") from None


def _read(ds, used: list[int]) -> ECG:
    syntax = str(ds.file_meta.get("TransferSyntaxUID") or "")
    if syntax not in _PLAIN:
        raise ECGInputError("This DICOM file stores its data compressed, which this reader does not take. Export it "
                            "uncompressed." if syntax else "The DICOM file does not say how its data is stored.")
    items = _Items(_PLAIN[syntax], used)
    groups = items(ds, "WaveformSequence")
    if not groups:
        uid = str(ds.get("SOPClassUID") or "")
        kind = next((v for k, v in _OTHER_CLASSES.items() if uid.startswith(k)), None)
        raise ECGInputError(f"This DICOM file holds {kind}, not an ECG recording. Export the ECG waveform itself."
                            if kind else "This DICOM file holds no ECG waveform.")
    rhythm, averaged = [], 0
    for g in groups[:MAX_CHANNELS]:
        channels = items(g, "ChannelDefinitionSequence")
        names = [_lead_name(c, items) for c in channels[:MAX_CHANNELS + 1]]
        if not any(names):
            continue
        rate = number(g.get("SamplingFrequency"), "sampling rate", 1e-3, 1e6)
        n = int(number(g.get("NumberOfWaveformSamples"), "number of samples", 0, 2**32))
        derived = str(g.get("WaveformOriginality") or "").strip().upper() == "DERIVED"
        if re.search("MEDIAN|AVERAG|REPRESENT", str(g.get("MultiplexGroupLabel") or "").upper()) \
                or (derived and n / rate < 2.5):
            averaged += 1
            continue
        rhythm.append((len(set(names) - {None}), n / rate, g, channels, names, rate, n))
    if not rhythm:
        raise ECGInputError("This DICOM file holds only averaged beats, not the rhythm recording." if averaged else
                            "This DICOM file holds a waveform, but no channel is named like a standard ECG lead.")
    _, _, g, channels, names, rate, n = max(rhythm, key=lambda r: r[:2])  # the first of equals
    cols = _leads(g, channels, names, rate, n, items)
    notes = left_out([None] * names.count(None))
    if len(rhythm) > 1:
        notes.append(f"The file holds {len(rhythm)} separate recordings; the one with the most standard leads was read.")
    m = re.fullmatch(r"(\d{1,3})([DWMY])", str(ds.get("PatientAge") or "").strip().upper(), re.A)
    age = age_years(m[1], PER_YEAR[{"Y": "years", "M": "months", "W": "weeks", "D": "days"}[m[2]]]) if m else None
    if age is None:
        recorded = next((d for d in (parse_date(ds.get(k)) for k in (
            "AcquisitionDateTime", "AcquisitionDate", "ContentDate", "StudyDate")) if d), None)
        age = age_between(parse_date(ds.get("PatientBirthDate")), recorded)
    return build(cols, rate, "dicom", "mV", notes, age=age, sex=sex_of(ds.get("PatientSex")))


class _Items:
    """The items of a sequence, parsed under the shared read limit (the library would parse them without one)."""

    def __init__(self, layout: tuple[bool, str], used: list[int]):
        (self.implicit, self.order), self.used = layout, used

    def __call__(self, ds, keyword: str) -> list:
        from pydicom.dataelem import RawDataElement
        from pydicom.filereader import read_sequence

        if keyword not in ds:
            return []
        raw = ds.get_item(keyword)
        if isinstance(raw, RawDataElement) and isinstance(raw.value, bytes):
            return list(read_sequence(_Counted(raw.value, self.used), self.implicit, self.order == "<",
                                      len(raw.value), "iso8859"))
        return list(raw.value or [])

    def first(self, ds, keyword: str):
        return next(iter(self(ds, keyword)), {})


def _lead_name(channel, items: _Items) -> str | None:
    """The standard lead a channel holds: by its code if that is a known one, else by its name in words."""
    source = items.first(channel, "ChannelSourceSequence")
    by_code = None
    m = re.fullmatch(r"(?:5\.6\.3-9-|2:)(\d{1,3})", str(source.get("CodeValue") or "").strip(), re.A)
    if m and str(source.get("CodingSchemeDesignator") or "").strip().upper() in ("SCPECG", "MDC"):
        by_code = _LEAD_NUMBER.get(m[1])
    words = (_LEAD_WORDS.match(str(t or "").strip()) for t in (source.get("CodeMeaning"), channel.get("ChannelLabel")))
    by_words = next((_WORD_LEAD[w[1].lower()] for w in words if w and w[1].lower() in _WORD_LEAD), None)
    if by_code and by_words and by_code.lstrip("-") != by_words.lstrip("-"):
        raise ECGInputError("The DICOM file names one channel as two different leads, so it cannot be read safely.")
    return by_code or by_words


def _leads(g, channels, names, rate: float, n: int, items: _Items) -> dict[str, np.ndarray]:
    """Every standard lead of one waveform group, in millivolts."""
    if int(number(g.get("NumberOfWaveformChannels"), "number of channels", 1, MAX_CHANNELS)) != len(channels):
        raise ECGInputError("The DICOM file does not describe all of its channels, so they cannot be told apart.")
    if n > MAX_LEAD_SAMPLES or n * len(channels) > MAX_TOTAL_SAMPLES:
        raise ECGInputError(TOO_LONG)
    bits = int(number(g.get("WaveformBitsAllocated"), "sample size", 1, 64))
    kind = _SAMPLE.get((str(g.get("WaveformSampleInterpretation") or "").strip().upper(), bits))
    if kind is None:
        raise ECGInputError("The DICOM file stores its samples in a way this reader does not know (it takes plain "
                            "8, 16 or 32-bit numbers).")
    dtype = np.dtype(items.order + kind)
    raw = g.get("WaveformData")
    if n == 0 or not isinstance(raw, bytes) or len(raw) < n * len(channels) * dtype.itemsize:
        raise ECGInputError("The waveform in the DICOM file is cut short.")
    x = np.frombuffer(raw, dtype, n * len(channels)).reshape(n, len(channels)).astype(np.float64)
    gap = _padding(g.get("WaveformPaddingValue"), dtype, x, rate)
    cols, skews = {}, []
    for j, (c, name) in enumerate(zip(channels, names)):
        if name is None:
            continue
        unit = PER_MV.get(str(items.first(c, "ChannelSensitivityUnitsSequence").get("CodeValue") or "").strip().lower())
        gain = _optional(c, "ChannelSensitivity", 0.0) * _optional(c, "ChannelSensitivityCorrectionFactor", 1.0)
        if unit is None or gain == 0:
            raise ECGInputError("The DICOM file does not state a usable amplitude scale for its leads.")
        y = (x[:, j] * gain + _optional(c, "ChannelBaseline", 0.0)) * unit
        y[gap[:, j]] = np.nan
        add_lead(cols, name, y)
        skews.append(1000 * (_optional(c, "ChannelTimeSkew", 0.0) + _optional(c, "ChannelSampleSkew", 0.0) / rate))
    if max(skews) - min(skews) > MAX_SKEW_MS:
        raise ECGInputError("The leads in the DICOM file start at different times, so they cannot be lined up.")
    return cols


def _optional(channel, keyword: str, default: float) -> float:
    v = channel.get(keyword)
    return default if v is None or str(v).strip() == "" else number(v, "channel description", -1e9, 1e9)


def _padding(value, dtype: np.dtype, x: np.ndarray, rate: float) -> np.ndarray:
    """Which samples are padding (not recorded). A padding value at the end of the number range cannot be signal. Some
    machines give 0, a value every ECG passes through: then only stretches of 0.1 s or more at either end of the
    recording, where every channel holds it, count."""
    if isinstance(value, bytes) and len(value) >= dtype.itemsize:
        value = np.frombuffer(value[: dtype.itemsize], dtype)[0]
    if value is None or isinstance(value, (bytes, str)):
        return np.zeros(x.shape, bool)
    here, info = x == float(value), np.iinfo(dtype)
    if float(value) in (info.min, info.max):
        return here
    inside = np.flatnonzero(~here.all(axis=1))
    if not len(inside):
        return here
    start, stop = int(inside[0]), int(inside[-1]) + 1
    edge = np.zeros(x.shape, bool)
    if start >= 0.1 * rate:
        edge[:start] = True
    if len(x) - stop >= 0.1 * rate:
        edge[stop:] = True
    return edge
