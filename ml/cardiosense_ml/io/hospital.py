"""Hospital ECG exports in XML: GE MUSE, Philips (SierraECG / PhilipsECG) and HL7 annotated ECG (aECG).

Each reader takes the XML tree from xmltree.parse (which has already dropped names, identifiers and free text) and
returns an `ECG` through `build`, so units, lead checks and notes work as for every other format. All three can store
an averaged beat next to the rhythm recording of 10 seconds or so: only the rhythm recording is read. What the file
states (rate, units, gain) is used as it is; if it is missing the file is refused, never guessed.
"""
from __future__ import annotations

import base64
import binascii
import re
import zlib
from datetime import date

import numpy as np

from . import xli, xmltree
from .ecg import ECG, LEADS, ECGInputError, build, canonical_lead, is_inverted

MAX_CHANNELS = 64
MAX_LEAD_SAMPLES = 1_200_000    # 10 minutes at 2000 Hz; a hospital 12-lead holds 5,000 to 11,000
MAX_TOTAL_SAMPLES = 10_000_000  # all channels together
TOO_LONG = "The recording is far longer than a hospital ECG, so it was not read."
PER_MV = {"uv": 1e-3, "microvolts": 1e-3, "microvolt": 1e-3, "mv": 1.0, "millivolts": 1.0, "millivolt": 1.0,
          "v": 1e3, "volts": 1e3, "nv": 1e-6}
PER_YEAR = {"years": 1.0, "months": 12.0, "weeks": 52.1775, "days": 365.2425, "hours": 8765.82}
# further leads a machine may record, safe to name in a note; any other label could hold something personal
_EXTRA_LEADS = re.compile(r"^(V[1-9]R|V[7-9]|X|Y|Z)$", re.I)


def read_xml(data: bytes) -> ECG:
    root = xmltree.parse(data)
    if root.tag == "restingecg":
        return _read_muse(root)
    if root.tag == "restingecgdata":
        return _read_philips(root)
    if root.tag == "annotatedecg":
        return _read_aecg(root)
    if root.tag == "cardiologyxml":
        raise ECGInputError("This is a GE CardioSoft XML file, which this reader does not take. Export the ECG as GE "
                            "MUSE XML, HL7 aECG or DICOM.")
    raise ECGInputError("This XML file is not an ECG format this reader knows. It takes GE MUSE XML, Philips ECG XML "
                        "and HL7 aECG.")


# ------------------------------------------------------------------------------------------------------ shared pieces

def number(text, what: str, low: float = -np.inf, high: float = np.inf) -> float:
    """A finite number within [low, high], or a plain error (what the file says is never quoted)."""
    try:
        v = float(str(text).strip())
    except ValueError:
        v = np.nan
    if not np.isfinite(v) or not low <= v <= high:
        raise ECGInputError(f"The file does not state a usable {what}.")
    return v


def age_years(value, per_year: float = 1.0) -> float | None:
    """Age in years, or None for blanks, words, placeholders (0, 999) and anything else outside 0-120."""
    try:
        v = float(str(value).strip()) / per_year
    except ValueError:
        return None
    return round(v, 2) if 0 < v <= 120 else None


def age_between(born: date | None, recorded: date | None) -> float | None:
    """Whole years between a birth date and the recording (months, under two years). The dates are not kept."""
    if not born or not recorded or recorded < born:
        return None
    months = (recorded.year - born.year) * 12 + recorded.month - born.month - (recorded.day < born.day)
    return age_years(max(months, 0.5), 12) if months < 24 else age_years(months // 12)


def parse_date(text, month_first: bool = False) -> date | None:
    """A date from 'YYYYMMDD...', 'YYYY-MM-DD...' or (month_first) 'MM-DD-YYYY'; None if it is not one."""
    s = str(text or "").strip()
    m = re.match(r"(\d{2})[-/](\d{2})[-/](\d{4})$" if month_first else r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})", s, re.A)
    if not m:
        return None
    a, b, c = (int(g) for g in m.groups())
    try:
        return date(c, a, b) if month_first else date(a, b, c)
    except ValueError:
        return None


def sex_of(text) -> str | None:
    return {"m": "m", "male": "m", "f": "f", "female": "f"}.get(str(text or "").strip().lower())


def lead_label(raw) -> str | None:
    """The standard lead name (with a leading minus if the label says the trace is inverted), or None."""
    lead = canonical_lead(raw)
    return None if lead is None else (f"-{lead}" if is_inverted(raw) else lead)


def left_out(labels: list) -> list[str]:
    """A note about channels that are not among the 12 leads; labels are quoted only if they are known lead names."""
    if not labels:
        return []
    named = [str(x).strip().upper() for x in labels if _EXTRA_LEADS.match(str(x).strip())]
    other = len(labels) - len(named)
    parts = [", ".join(named[:8])] if named else []
    if other:
        parts.append(f"{other} with {'another name' if other == 1 else 'other names'}")
    return [f"Ignored channels that are not standard ECG leads: {' and '.join(parts)}."]


def add_lead(cols: dict, name: str, values: np.ndarray) -> None:
    if name.lstrip("-") in {k.lstrip("-") for k in cols}:
        raise ECGInputError(f"Lead {name.lstrip('-')} appears twice in the file.")
    cols[name] = values


def _with_gaps(x: np.ndarray) -> np.ndarray:
    """int16 samples as floats; -32768, the end of the range and the usual code for "no value", becomes a gap."""
    out = x.astype(np.float64)
    out[out == -32768] = np.nan
    return out


def _base64(text, what: str) -> bytes:
    """Strict base64: only its alphabet and white space, correctly padded."""
    packed = "".join((text or "").split())
    if not packed:
        raise ECGInputError(f"The file holds no samples for {what}.")
    try:
        return base64.b64decode(packed.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError):
        raise ECGInputError(f"The samples of {what} are damaged or cut short.") from None


def _text(node, path: str) -> str:
    found = node.find(path) if node is not None else None
    return (found.text or "").strip() if found is not None else ""


# ------------------------------------------------------------------------------------------------------------ GE MUSE

def _read_muse(root) -> ECG:
    """GE MUSE "RestingECG" XML. Samples are base64 int16 times LeadAmplitudeUnitsPerBit (4.88 uV in every file seen);
    eight leads are stored and III, aVR, aVL and aVF are computed from I and II, as MUSE does. Each lead carries the
    CRC-32 of its bytes, which is checked."""
    waves = root.findall("waveform")
    rhythm = [w for w in waves if _text(w, "waveformtype").lower() == "rhythm"]
    if not rhythm:
        raise ECGInputError("This MUSE file holds only averaged beats, not the rhythm recording. Export it again "
                            "with the rhythm waveform included." if waves else
                            "This MUSE file holds no waveform, only the report. Export it again with waveforms.")
    wave = max(rhythm, key=lambda w: len({canonical_lead(_text(d, "leadid")) for d in w.findall("leaddata")} - {None}))
    fs = number(_text(wave, "samplebase"), "sampling rate", 1, 100_000) * 10 ** number(
        _text(wave, "sampleexponent") or 0, "sampling rate", -6, 6)
    leads = wave.findall("leaddata")
    if len(leads) > MAX_CHANNELS:
        raise ECGInputError("The file holds far more channels than an ECG has.")
    cols, skipped, starts, off, changed = {}, [], set(), [], []
    for d in leads:
        name = lead_label(_text(d, "leadid"))
        if name is None:
            skipped.append(_text(d, "leadid"))
            continue
        what = f"lead {name}"
        if (_text(d, "leadsamplesize") or "2") != "2":
            raise ECGInputError("This MUSE file does not store 16-bit samples, so it cannot be read safely.")
        raw = _base64(_text(d, "waveformdata"), what)
        for tag, size in (("leadbytecounttotal", 1), ("leadsamplecounttotal", 2)):
            if _text(d, tag) and number(_text(d, tag), "sample count", 0, 1e9) * size != len(raw):
                raise ECGInputError(f"The samples of {what} are damaged or cut short: the file states another number.")
        if len(raw) % 2:
            raise ECGInputError(f"The samples of {what} are damaged or cut short.")
        if len(raw) // 2 > MAX_LEAD_SAMPLES:
            raise ECGInputError(TOO_LONG)
        unit = PER_MV.get(_text(d, "leadamplitudeunits").lower())
        if unit is None:
            raise ECGInputError("The file does not state a usable amplitude unit.")
        gain = number(_text(d, "leadamplitudeunitsperbit"), "amplitude per bit", 1e-9, 1e6)
        crc = _text(d, "leaddatacrc32")
        if re.fullmatch(r"\d{1,10}", crc, re.A) and int(crc) and int(crc) != zlib.crc32(raw):  # 0: none was written
            changed.append(name)
        if _text(d, "leadoff").lower() == "true":
            off.append(name)
        starts.add((_text(d, "leadtimeoffset") or "0", _text(d, "leadoffsetfirstsample") or "0"))
        add_lead(cols, name, _with_gaps(np.frombuffer(raw, "<i2")) * gain * unit)
    if len(starts) > 1:
        raise ECGInputError("The leads in this MUSE file start at different times, so they cannot be lined up.")
    notes = left_out(skipped)
    if len(rhythm) > 1:
        notes.append(f"The file holds {len(rhythm)} rhythm recordings; the one with the most standard leads was read.")
    if changed:
        notes.append(f"The file's own checksum does not match lead{'s' if len(changed) > 1 else ''} "
                     f"{', '.join(changed)}: the samples were changed or damaged after the file was written.")
    if off:
        notes.append(f"The ECG machine marked lead{'s' if len(off) > 1 else ''} {', '.join(off)} as disconnected "
                     "during the recording.")
    who = root.find("patientdemographics")
    age = age_years(_text(who, "patientage"), PER_YEAR.get((_text(who, "ageunits") or "years").lower(), np.nan))
    if age is None:
        age = age_between(parse_date(_text(who, "dateofbirth"), month_first=True),
                          parse_date(_text(root, "testdemographics/acquisitiondate"), month_first=True))
    return build(cols, fs, "muse-xml", "mV", notes, age=age, sex=sex_of(_text(who, "gender")))


# ------------------------------------------------------------------------------------------------------------ Philips

_PHILIPS_12 = {"std-12", "10-wire"}


def _read_philips(root) -> ECG:
    """Philips "SierraECG" 1.03 and "PhilipsECG" 1.04 XML. Samples are int16 times the stated resolution (uV a step),
    lead after lead, usually XLI-compressed (xli.py). In a compressed file III, aVR, aVL and aVF hold only their
    difference from what the other limb leads predict, and are restored here."""
    wave = next(root.iter("parsedwaveforms"), None)
    if wave is None or not (wave.text or "").strip():
        raise ECGInputError("This Philips file holds only averaged beats, not the rhythm recording. Export it again "
                            "with the waveforms included." if next(root.iter("repbeats"), None) is not None else
                            "This Philips file holds no waveform, only the report. Export it again with waveforms.")
    signal = root.find("dataacquisition/signalcharacteristics")

    def stated(*names):  # on the waveform itself (1.04), else in the signal description (1.03)
        return next((t for t in [(wave.get(n) or "").strip() for n in names] + [_text(signal, n) for n in names] if t), "")

    fs = number(stated("samplespersecond", "samplingrate"), "sampling rate", 1, 100_000)
    resolution = number(stated("resolution", "signalresolution"), "amplitude per step", 1e-6, 1e6)
    if (stated("bitspersample", "nbitspersample") or "16") != "16" or stated("signalsigned").lower() == "false":
        raise ECGInputError("This Philips file does not store signed 16-bit samples, so it cannot be read safely.")
    if stated("dataencoding").lower() != "base64":
        raise ECGInputError("This Philips file stores its waveform in an encoding this reader does not know.")
    labels = (wave.get("leadlabels") or "").split()
    if labels and wave.get("numberofleads"):
        labels = labels[: int(number(wave.get("numberofleads"), "number of leads", 1, MAX_CHANNELS))]
    if not labels and _text(signal, "acquisitiontype").lower() in _PHILIPS_12:
        labels = list(LEADS)  # version 1.03 names no leads: a standard 12-lead is always in this order
    if not labels or len(labels) > MAX_CHANNELS:
        raise ECGInputError("This Philips file does not name its leads, so they cannot be told apart safely.")
    n = round(number(wave.get("durationperchannel"), "recording length", 1, 1e9) * fs / 1000)  # it is in milliseconds
    if n > MAX_LEAD_SAMPLES or n * len(labels) > MAX_TOTAL_SAMPLES:
        raise ECGInputError(TOO_LONG)
    raw = _base64(wave.text, "the recording")
    method = stated("compressmethod", "compression").lower()
    packed = method not in ("", "none", "uncompressed") and stated("compressflag").lower() != "false"
    if packed and method != "xli":
        raise ECGInputError("The Philips file uses a waveform compression this reader does not know.")
    if packed:
        data = xli.decode(raw, len(labels), n)
    elif len(raw) >= 2 * n * len(labels):
        data = [np.frombuffer(raw, "<i2", n, 2 * n * k) for k in range(len(labels))]
    else:
        raise ECGInputError("The waveform in this Philips file is cut short.")
    names = [lead_label(l) for l in labels]
    if len(set(names) - {None}) != len([x for x in names if x]):
        raise ECGInputError("A lead appears twice in the file.")
    # only compressed files are known to store differences; a plain one is taken as it is if its limb leads fit
    for leads in (([] if packed else [data]) + [_restore_limb_leads(names, data)]):
        if leads is None:
            continue
        stop = _calibration_start(leads, fs)
        leads = [x[:stop] for x in leads]
        if packed or _obeys_einthoven(names, leads):
            break
    else:
        raise ECGInputError("The limb leads in this Philips file do not fit together, so it cannot be read safely.")
    cols = {name: _with_gaps(x) * resolution / 1000 for name, x in zip(names, leads) if name}
    who = root.find("patient/generalpatientdata")
    # the "defaultage" attribute is the machine's setting, not the patient's age: it is never read
    age = next((a for a in (age_years(_text(who, f"age/{unit}"), per) for unit, per in PER_YEAR.items()) if a), None)
    taken = root.find("dataacquisition")
    if age is None and taken is not None:
        age = age_between(parse_date(_text(who, "age/dateofbirth")), parse_date(taken.get("date")))
    notes = left_out([l for l, x in zip(labels, names) if not x])
    if stop < n:
        notes.append(f"The last {(n - stop) / fs:.1f} s of the file hold the machine's calibration pulse, not the ECG; "
                     "they were left out.")
    return build(cols, fs, "philips-xml", "mV", notes, age=age, sex=sex_of(_text(who, "sex")))


def _calibration_start(data: list, fs: float) -> int:
    """Where the calibration pulse at the end begins (the recording's length if there is none). Every real file seen
    ends with 0.4 s that are no ECG: zero, then 1 mV for 0.2 s, then zero, the same in all twelve leads."""
    x = np.stack(data)
    differs = np.flatnonzero((x != x[0]).any(axis=0))
    start = int(differs[-1]) + 1 if len(differs) else 0
    return start if len(data) > 2 and x.shape[1] - start >= 0.1 * fs else x.shape[1]


def _obeys_einthoven(names: list, data: list) -> bool:
    """True if the six limb leads are stored as they are (or not all six are there to compare)."""
    if not set(LEADS[:6]) <= set(names):
        return True
    i, ii, iii, avr, avl, avf = (data[names.index(l)].astype(np.float64) for l in LEADS[:6])
    errors = (iii - (ii - i), avr + (i + ii) / 2, avl - (i - iii) / 2, avf - (ii + iii) / 2)
    return max(float(np.std(e)) for e in errors) <= 0.1 * float(np.std(i) + np.std(ii)) + 1


def _restore_limb_leads(names: list, data: list) -> list | None:
    """III, aVR, aVL and aVF from I, II and their stored differences (halves round down, as in the files).
    None if some of the limb leads are missing, so the differences cannot be resolved."""
    if not set(LEADS[:6]) <= set(names):
        return None if set(LEADS[2:6]) & set(names) else data
    at = {l: names.index(l) for l in LEADS[:6]}
    i, ii, d3, dr, dl, df = (data[at[l]].astype(np.int64) for l in LEADS[:6])
    iii = ii - i - d3
    out = list(data)
    for lead, x in (("III", iii), ("aVR", -((i + ii) // 2) - dr), ("aVL", (i - iii) // 2 - dl),
                    ("aVF", (ii + iii) // 2 - df)):
        out[at[lead]] = x
    return out


# ----------------------------------------------------------------------------------------------------------- HL7 aECG

def _read_aecg(root) -> ECG:
    """HL7 v3 annotated ECG (aECG, the FDA's format). A series of kind RHYTHM holds sequence sets; in each, one
    sequence gives the sampling step and the others one lead each, as value = origin + scale * digits."""
    rhythm = [s for s in root.findall("component/series") if _code(s) != "REPRESENTATIVE_BEAT"]
    sets = [q for s in rhythm for q in s.findall("component/sequenceset")]
    if not sets:
        raise ECGInputError("This aECG file holds only averaged beats, not the rhythm recording." if
                            next(root.iter("sequenceset"), None) is not None else "This aECG file holds no waveform.")
    count = lambda q: len({lead_label(_lead_code(x)) for x in q.findall("component/sequence")} - {None})
    sets = [q for q in sets if count(q)]
    if not sets:
        raise ECGInputError("This aECG file holds no standard ECG leads.")
    sequences = max(sets, key=count).findall("component/sequence")  # the first of equals
    if len(sequences) > MAX_CHANNELS:
        raise ECGInputError("The file holds far more channels than an ECG has.")
    step, cols, skipped = None, {}, []
    for x in sequences:
        value = x.find("value")
        if _code(x).startswith("TIME"):
            inc = value.find("increment") if value is not None else None
            unit = {"s": 1.0, "ms": 1e-3, "us": 1e-6}.get((inc.get("unit") or "").strip().lower()) \
                if inc is not None else None
            if unit:
                step = number(inc.get("value"), "sampling rate", 1e-9, 1e9) * unit
            continue
        name = lead_label(_lead_code(x))
        if name is None:
            skipped.append(_lead_code(x))
        else:
            add_lead(cols, name, _aecg_samples(value, name))
    if step is None:
        raise ECGInputError("The file does not state a usable sampling rate.")
    notes = left_out(skipped)
    if len(sets) > 1:
        notes.append(f"The file holds {len(sets)} separate recordings; the one with the most standard leads was read.")
    units = {"a": "years", "mo": "months", "wk": "weeks", "d": "days", "h": "hours"}
    age = next((a for a in (age_years(v.get("value"), PER_YEAR[units[v.get("unit")]])
                            for o in root.iter("relatedobservation") if _code(o) == "21612-7"  # LOINC "reported age"
                            for v in o.findall("value") if v.get("unit") in units) if a), None)
    sex, who = None, next(root.iter("subjectdemographicperson"), None)
    if who is not None:
        gender, born, when = who.find("administrativegendercode"), who.find("birthtime"), root.find("effectivetime")
        sex = sex_of(gender.get("code")) if gender is not None else None
        if age is None and born is not None and when is not None:
            recorded = next((d for d in (parse_date(t.get("value")) for t in when.iter()) if d), None)
            age = age_between(parse_date(born.get("value")), recorded)
    return build(cols, round(1 / step, 6), "hl7-aecg", "mV", notes, age=age, sex=sex)


def _code(node) -> str:
    c = node.find("code")
    return (c.get("code") or "").strip().upper() if c is not None else ""


def _lead_code(sequence) -> str:
    """'AVR' from MDC_ECG_LEAD_AVR (IEEE 11073 names)."""
    return _code(sequence).removeprefix("MDC_ECG_LEAD_")


def _aecg_samples(value, name: str) -> np.ndarray:
    """One lead in millivolts."""
    text = (value.findtext("digits") or "") if value is not None else ""
    if not text.strip():
        raise ECGInputError(f"The file holds no samples for lead {name}.")
    if len(text) > 14 * MAX_LEAD_SAMPLES:
        raise ECGInputError(TOO_LONG)
    try:
        x = np.array(text.split(), dtype=np.float64)
    except ValueError:
        x = np.array([np.nan])
    if not np.isfinite(x).all():
        raise ECGInputError(f"Some samples of lead {name} are not numbers.")

    def in_mv(tag):
        q = value.find(tag)
        unit = PER_MV.get((q.get("unit") or "").strip().lower()) if q is not None else None
        if unit is None:
            raise ECGInputError("The file does not state a usable amplitude scale and unit.")
        return number(q.get("value"), "amplitude scale", -1e9, 1e9) * unit

    scale = in_mv("scale")
    if scale == 0:
        raise ECGInputError("The file does not state a usable amplitude scale and unit.")
    return (in_mv("origin") if value.find("origin") is not None else 0.0) + scale * x
