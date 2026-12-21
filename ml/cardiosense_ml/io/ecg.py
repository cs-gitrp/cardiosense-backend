"""The one clean form every uploaded ECG is turned into, plus the checks that keep it honest.

An `ECG` holds a [time, 12] float32 signal in millivolts, in the standard lead order, with NaN for leads that are
missing. Every assumption made while reading (guessed units, guessed sampling rate, derived leads, cropping) is
recorded in `notes`, so the product can show it instead of hiding it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LIMB = ("I", "II", "III", "aVR", "aVL", "aVF")

MIN_SECONDS = 2.5        # shortest window the models read
MAX_SECONDS = 600.0      # longer recordings are cut to the first 10 minutes
MIN_FS, MAX_FS = 50.0, 10000.0
MAX_FILL_SECONDS = 0.1   # dropouts up to this long, inside a lead, are interpolated; longer gaps stay not recorded
MAX_ABS_MV = 1000.0      # beyond 1 V no electrode signal is physical: the file is corrupted

# Notes that record a guess which, if wrong, changes what a model reads (time scale, lead identity, invented samples),
# or a warning the file itself carries about its samples.
# A unit guess is not here: the accepted mV/uV/V amplitude ranges are far apart, so it cannot be silently wrong.
CAUTION_NOTES = (
    "The sampling rate was not stated",
    "Channels had no names",
    "The limb leads do not agree",
    "The file's own checksum does not match",
    "The ECG machine marked lead",
)


class ECGInputError(ValueError):
    """A problem the person uploading can fix; the message is shown to them as is."""


_ALIASES = {
    "i": "I", "ii": "II", "iii": "III", "avr": "aVR", "avl": "aVL", "avf": "aVF",
    "v1": "V1", "v2": "V2", "v3": "V3", "v4": "V4", "v5": "V5", "v6": "V6",
    "mlii": "II", "leadi": "I", "leadii": "II", "leadiii": "III", "lead1": "I", "lead2": "II", "lead3": "III",
    "d1": "I", "d2": "II", "d3": "III", "di": "I", "dii": "II", "diii": "III",
}


def is_inverted(name: str) -> bool:
    """True for labels like '-aVR' or '−aVR' (Cabrera display, common in Scandinavia): the trace is upside down."""
    s = str(name).strip()
    return s[:1] in ("-", "\u2212", "\u2013") and canonical_lead(s[1:]) is not None


def canonical_lead(name: str) -> str | None:
    """Map a lead label from any common convention to the standard name, or None if unknown.

    A leading minus ('-aVR') still maps to the lead; use is_inverted() to flip its sign.
    """
    key = "".join(ch for ch in str(name).lower() if ch.isalnum())
    if key.startswith("lead") and key[4:] in _ALIASES:
        key = key[4:]
    if key.startswith("ecg") and key[3:] in _ALIASES:
        key = key[3:]
    return _ALIASES.get(key)


@dataclass
class ECG:
    signal: np.ndarray                      # [time, 12] mV, NaN where a lead is missing
    fs: float
    source: str                              # format read, e.g. "wfdb", "csv", "apple-watch"
    notes: list[str] = field(default_factory=list)
    derived: tuple[str, ...] = ()            # leads computed from others (Einthoven/Goldberger)
    age: float | None = None
    sex: str | None = None                   # "f" / "m" when the file says so

    @property
    def seconds(self) -> float:
        return self.signal.shape[0] / self.fs

    @property
    def present(self) -> tuple[str, ...]:
        return tuple(l for j, l in enumerate(LEADS) if np.isfinite(self.signal[:, j]).any())

    @property
    def cautions(self) -> list[str]:
        """The notes that are guesses a reading depends on (see CAUTION_NOTES), plus filled-in gaps."""
        return [n for n in self.notes if n.startswith(CAUTION_NOTES) or "filled by interpolation" in n
                or "only partly recorded" in n]

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(l for l in LEADS if l not in self.present)

    def summary(self) -> dict:
        return {"source": self.source, "fs": self.fs, "seconds": round(self.seconds, 2),
                "leads_present": list(self.present), "leads_missing": list(self.missing),
                "leads_derived": list(self.derived), "notes": list(self.notes)}


def build(columns: dict[str, np.ndarray], fs: float, source: str, units: str | None = None,
          notes: list[str] | None = None, age=None, sex=None, derive_limb: bool = True) -> ECG:
    """Assemble an ECG from {lead label: samples}. Unknown labels are ignored (and noted)."""
    notes = list(notes or [])
    if not columns:
        raise ECGInputError("No ECG leads were found in the file.")
    if not (MIN_FS <= float(fs) <= MAX_FS):
        raise ECGInputError(f"Sampling rate {fs:g} Hz is outside the supported range ({MIN_FS:g}-{MAX_FS:g} Hz).")
    mapped: dict[str, np.ndarray] = {}
    unknown = []
    for raw_name, values in columns.items():
        lead = canonical_lead(raw_name)
        if lead is None:
            unknown.append(str(raw_name))
            continue
        if lead in mapped:
            raise ECGInputError(f"Lead {lead} appears twice in the file.")
        arr = np.asarray(values, dtype=np.float64).ravel()
        if is_inverted(raw_name):
            arr = -arr
            notes.append(f"Lead '{raw_name}' is shown inverted (Cabrera display); it was flipped back to {lead}.")
        mapped[lead] = arr
    if unknown:
        notes.append(f"Ignored channels that are not standard ECG leads: {', '.join(unknown[:6])}.")
    if not mapped:
        raise ECGInputError("None of the channels are named like standard ECG leads (I, II, III, aVR, aVL, aVF, V1-V6).")
    lengths = {len(v) for v in mapped.values()}
    if len(lengths) != 1:
        raise ECGInputError("The leads have different lengths, so they cannot be lined up.")
    n = lengths.pop()
    if n / fs < MIN_SECONDS:
        raise ECGInputError(f"The recording is {n / fs:.1f} s long; at least {MIN_SECONDS:g} s is needed.")

    sig = np.full((n, 12), np.nan, dtype=np.float64)
    for lead, arr in mapped.items():
        sig[:, LEADS.index(lead)] = arr
    finite = np.isfinite(sig)
    if not finite.any():
        raise ECGInputError("The file contains no numeric samples.")
    gaps = (~finite[:, [LEADS.index(l) for l in mapped]]).mean()
    if gaps > 0.2:
        raise ECGInputError(f"{gaps:.0%} of the samples are missing or not numbers.")
    if gaps > 0:
        filled = _fill_dropouts(sig, int(MAX_FILL_SECONDS * fs))
        if filled:
            notes.append(f"{filled / sig[:, [LEADS.index(l) for l in mapped]].size:.1%} of samples were brief "
                         f"dropouts (up to {MAX_FILL_SECONDS:g} s) and were filled by interpolation.")
        left = (~np.isfinite(sig[:, [LEADS.index(l) for l in mapped]])).any(axis=0)
        if left.any():
            partial = [l for l, k in zip(mapped, left) if k]
            notes.append(f"Lead{'s' if len(partial) > 1 else ''} {', '.join(partial)} "
                         f"{'are' if len(partial) > 1 else 'is'} only partly recorded; the gaps are left empty, "
                         "not filled in.")

    present = [j for j in range(12) if np.isfinite(sig[:, j]).all()]
    means, sds = np.nanmean(sig[:, present], axis=0), np.nanstd(sig[:, present], axis=0)
    if len(present) >= 2 and np.all(np.abs(means) < 1e-3) and np.all(np.abs(sds - 1) < 1e-2):
        raise ECGInputError(
            "The values look normalised (every lead has mean 0 and standard deviation 1), not recorded in "
            "millivolts. Upload the original recording so amplitudes can be measured.")
    scale, unit_note = _to_millivolts(sig, units)
    sig *= scale
    if np.nanmax(np.abs(sig)) > MAX_ABS_MV:
        raise ECGInputError(f"Some samples are beyond {MAX_ABS_MV / 1000:g} V, which no ECG reaches; "
                            "the file looks corrupted.")
    if unit_note:
        notes.append(unit_note)

    derived: list[str] = []
    if derive_limb:
        sig, derived = _derive_limb_leads(sig)
        if derived:
            notes.append(f"Leads {', '.join(derived)} were computed from leads I and II (Einthoven/Goldberger).")
    notes.extend(_limb_consistency(sig, derived))

    if n / fs > MAX_SECONDS:
        keep = int(MAX_SECONDS * fs)
        sig = sig[:keep]
        notes.append(f"Only the first {MAX_SECONDS / 60:.0f} minutes of the recording are used.")
    return ECG(sig.astype(np.float32), float(fs), source, notes, tuple(derived), age, sex)


_UNIT_SCALE = {"mv": 1.0, "millivolt": 1.0, "millivolts": 1.0, "uv": 1e-3, "µv": 1e-3, "μv": 1e-3, "mkv": 1e-3,
               "microvolt": 1e-3, "microvolts": 1e-3, "v": 1e3, "volt": 1e3, "volts": 1e3, "nv": 1e-6}


def _to_millivolts(sig: np.ndarray, units: str | None) -> tuple[float, str | None]:
    if units:
        key = units.strip().lower().replace(" ", "")
        if key in _UNIT_SCALE:
            return _UNIT_SCALE[key], None
        raise ECGInputError(f"Unknown signal unit '{units}'. Use mV, uV or V.")
    # No unit given: judge by the size of the waveform. Typical 12-lead QRS peaks are 0.3-3 mV.
    sig = sig[:, np.isfinite(sig).any(axis=0)]
    centred = sig - np.nanmedian(sig, axis=0)
    amp = np.nanpercentile(np.abs(centred), 99)
    if not np.isfinite(amp) or amp == 0:
        return 1.0, None
    if 0.05 <= amp <= 15:
        return 1.0, "Units were not stated; values look like millivolts."
    if 50 <= amp <= 15000:
        return 1e-3, "Units were not stated; values look like microvolts and were converted to millivolts."
    if 5e-5 <= amp <= 0.015:
        return 1e3, "Units were not stated; values look like volts and were converted to millivolts."
    raise ECGInputError(
        f"The signal amplitude ({amp:.3g}) does not look like an ECG in mV, uV or V. "
        "If the file holds normalised or scaled values, export it in millivolts.")


def _fill_dropouts(sig: np.ndarray, max_len: int) -> int:
    """Interpolate gaps of at most max_len samples that lie inside a lead (recorded on both sides). In place.
    Returns the number of samples filled. Gaps at either end, or longer ones, are left as NaN: filling them would
    invent signal (a lead that stops early would become a flat line)."""
    filled = 0
    for j in range(sig.shape[1]):
        ok = np.isfinite(sig[:, j])
        if ok.all() or not ok.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[1, ok.astype(np.int8), 1]))
        for a, b in zip(edges[::2], edges[1::2]):  # [a, b) is a gap
            if a > 0 and b < len(ok) and b - a <= max_len:
                sig[a:b, j] = np.interp(np.arange(a, b), [a - 1, b], [sig[a - 1, j], sig[b, j]])
                filled += b - a
    return filled


def _derive_limb_leads(sig: np.ndarray) -> tuple[np.ndarray, list[str]]:
    have = {l: np.isfinite(sig[:, LEADS.index(l)]).all() for l in LIMB}
    if not (have["I"] and have["II"]):
        return sig, []
    i, ii = sig[:, LEADS.index("I")], sig[:, LEADS.index("II")]
    formulas = {"III": ii - i, "aVR": -(i + ii) / 2, "aVL": i - ii / 2, "aVF": ii - i / 2}
    derived = []
    for lead, values in formulas.items():
        if not have[lead]:
            sig[:, LEADS.index(lead)] = values
            derived.append(lead)
    return sig, derived


def _limb_consistency(sig: np.ndarray, derived: list[str]) -> list[str]:
    """If all six limb leads were recorded, they must satisfy III = II - I and aVR + aVL + aVF = 0."""
    if derived or not all(np.isfinite(sig[:, LEADS.index(l)]).all() for l in LIMB):
        return []
    g = lambda l: sig[:, LEADS.index(l)]
    scale = np.std(g("II")) + np.std(g("I")) + 1e-9
    e1 = np.std(g("III") - (g("II") - g("I"))) / scale
    e2 = np.std(g("aVR") + g("aVL") + g("aVF")) / scale
    if e1 > 0.25 or e2 > 0.25:
        return ["The limb leads do not agree with each other (III should equal II minus I). "
                "Leads may be mislabelled, swapped or recorded separately."]
    return []


MIN_SEGMENT_SECONDS = 0.25  # shorter recorded stretches are too short to resample cleanly and are dropped


def _runs(finite: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of each stretch of consecutive True values."""
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(np.int8), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def resample(ecg: ECG, fs_out: float) -> np.ndarray:
    """Return the signal at fs_out (polyphase, anti-aliased). Missing samples stay missing.

    A lead recorded only in part (a 3x4 printout shows each lead for 2.5 s) is resampled one recorded stretch at a
    time, so the stretches stay where they were in time and no filter smears across a gap. Stretches shorter than
    MIN_SEGMENT_SECONDS are dropped, and each stretch starts on the nearest output sample (at most half an output
    sample, 5 ms at 100 Hz, off).

    The rate change is the rational up/down nearest fs_out / fs (denominator <= 1000), and the output grid is that
    exact ratio, so a full lead always fills it (an odd rate like 999.9 Hz comes out at fs_out within 0.1%).
    """
    from fractions import Fraction

    from scipy.signal import resample_poly

    if abs(ecg.fs - fs_out) < 1e-6:
        return ecg.signal.copy()
    frac = Fraction(fs_out / ecg.fs).limit_denominator(1000)
    ratio = frac.numerator / frac.denominator
    out = np.full((int(round(ecg.signal.shape[0] * ratio)), 12), np.nan, np.float32)
    for j in range(12):
        col = ecg.signal[:, j]
        finite = np.isfinite(col)
        for a, b in ([(0, len(col))] if finite.all() else _runs(finite)):
            if b - a < MIN_SEGMENT_SECONDS * ecg.fs:
                continue
            r = resample_poly(col[a:b].astype(np.float64), frac.numerator, frac.denominator)
            lo = int(round(a * ratio))
            hi = min(lo + len(r), int(round(b * ratio)), len(out))
            out[lo:hi, j] = r[: hi - lo]
    return out


def model_window(ecg: ECG, fs: float = 100.0, max_seconds: float = 10.0,
                 allow_missing: bool = False) -> tuple[np.ndarray, list[str]]:
    """Signal for the 12-lead models: resampled to fs, at most `max_seconds` long, never padded.

    The models average over 2.5 s windows, so any length from 2.5 s works without padding (padding adds flat
    signal, which a model can mistake for disease). All 12 leads must be present (I and II are enough for the
    other limb leads); a missing lead would reach the model as a flat line it never saw in training.
    allow_missing: for lead-presence-aware models, which take NaN for what was not recorded.
    """
    if not ecg.present:
        raise ECGInputError("No lead has any recorded signal.")
    if ecg.missing and not allow_missing:
        raise ECGInputError(
            f"A 12-lead analysis needs all 12 leads; {', '.join(ecg.missing)} are missing. "
            "The tracing, measurements and quality check still work.")
    notes = []
    x = resample(ecg, fs)
    n = int(round(max_seconds * fs))
    if len(x) > n:
        x = x[:n]
        notes.append(f"The first {max_seconds:g} s of {ecg.seconds:.0f} s were analysed.")
    return x.astype(np.float32), notes
