"""The library of normal ECGs and the search for a person's normal twin at request time.

Search (rules fixed in build.py before any result):
  1. the person's rate and QRS axis give the candidates. An axis outside the normal range (-30 to 90 degrees) is moved
     to its nearest end: the axis is then itself a difference, and is reported as one;
  2. TIERS, the first with enough candidates: rate within 10 bpm and axis within 20 degrees, same sex, age within 15
     years; then without the age; then without the sex; then rate within 15 bpm and axis within 30 degrees;
  3. among them, the nearest in the embedding the model's map uses (ECGFounder, PCA-128, int8; evidence/mapping.py).
     Farther than the 99th percentile of fold-9 abnormal ECGs from their twins: no close match, and we say so.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..measure import LEADS
from .beat import AMPS, LENGTH

VERSION = "1"
LIBRARY_FILE, CARD_FILE = "library.npz", "card.json"
AXIS_NORMAL = (-30.0, 90.0)
# (name, rate tolerance bpm, axis tolerance degrees, use sex, age tolerance years or None, fewest candidates)
TIERS = (("close", 10.0, 20.0, True, 15.0, 10), ("any_age", 10.0, 20.0, True, None, 10),
         ("any_age_or_sex", 10.0, 20.0, False, None, 10), ("wider", 15.0, 30.0, False, None, 1))
IVS = ("heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms", "axis_deg")
BOUNDS = ("p_on", "qrs_on", "qrs_off", "t_off")
WAVE_STEP_MV = 0.002


def pack(wave: np.ndarray) -> np.ndarray:
    """[n, LENGTH, 12] mV -> int16 steps of 2 uV, first differences over time (small numbers: compress well)."""
    q = np.round(np.asarray(wave, float) / WAVE_STEP_MV).astype(np.int32)
    return np.diff(q, axis=1, prepend=0).astype(np.int16)


def unpack(d: np.ndarray) -> np.ndarray:
    return (np.cumsum(d.astype(np.int32), axis=-2) * WAVE_STEP_MV).astype(np.float32)


def axis_difference(a, b):
    """a - b in (-180, 180]."""
    return (np.asarray(a, float) - b + 180.0) % 360.0 - 180.0


def clamp_axis(axis: float) -> float:
    lo, hi = AXIS_NORMAL
    if lo <= axis <= hi:
        return axis
    return lo if abs(float(axis_difference(axis, lo))) <= abs(float(axis_difference(axis, hi))) else hi


class NoMatch(Exception):
    """No twin to show: code and a plain sentence."""

    def __init__(self, code: str, text: str, distance: float | None = None):
        super().__init__(text)
        self.code, self.text, self.distance = code, text, distance


class Library:
    """library.npz plus the embedding of each of its records (from the map's data, by ecg_id). Read-only after load."""

    def __init__(self, folder: str | Path, map_ids: np.ndarray, map_z: np.ndarray):
        folder = Path(folder)
        self.card = json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))
        data = (folder / LIBRARY_FILE).read_bytes()
        import hashlib
        import io

        if hashlib.sha256(data).hexdigest() != self.card["library"]["sha256"]:
            raise RuntimeError(f"{LIBRARY_FILE} does not match {CARD_FILE} (wrong or corrupted file, or a git LFS pointer)")
        self._set(dict(np.load(io.BytesIO(data))), map_ids, map_z)
        self.cal = self.card["calibration"]
        self.max_distance = float(self.cal["max_distance"])

    @classmethod
    def from_arrays(cls, arrays: dict, map_ids, map_z, cal: dict | None = None, max_distance: float = math.inf):
        """For build.py, before a card exists."""
        self = cls.__new__(cls)
        self.card, self.cal, self.max_distance = {}, cal or {}, max_distance
        self._set(arrays, map_ids, map_z)
        return self

    def _set(self, a: dict, map_ids, map_z):
        pos = {int(e): i for i, e in enumerate(np.asarray(map_ids))}
        rows = np.array([pos[int(e)] for e in a["ecg_id"]])
        self.a = a
        self.z = np.asarray(map_z)[rows].astype(np.float32)
        iv = a["intervals"]
        self.hr, self.axis = iv[:, IVS.index("heart_rate_bpm")], iv[:, IVS.index("axis_deg")]
        self.age, self.sex = a["age"].astype(float), a["sex"]  # sex: 0 male, 1 female (PTB-XL), -1 unknown

    def __len__(self) -> int:
        return len(self.a["ecg_id"])

    def candidates(self, hr: float, axis: float, sex: str | None, age: float | None):
        """(indices, tier name, relaxed) or NoMatch. relaxed: what was asked for and could not be matched."""
        sx = {"m": 0, "f": 1}.get((sex or "").strip().lower()[:1])
        ag = float(age) if age is not None and math.isfinite(float(age)) else None
        dr, da = np.abs(self.hr - hr), np.abs(axis_difference(self.axis, clamp_axis(axis)))
        seen = set()
        for name, tr, ta, use_sex, tage, fewest in TIERS:
            ok = (dr <= tr) & (da <= ta)
            want_sex, want_age = use_sex and sx is not None, tage is not None and ag is not None
            if (tr, ta, want_sex, want_age) in seen:  # the same question again (sex or age unknown)
                continue
            seen.add((tr, ta, want_sex, want_age))
            if want_sex:
                ok &= self.sex == sx
            if want_age:
                ok &= np.abs(self.age - min(ag, 90.0)) <= tage
            if ok.sum() >= fewest:
                relaxed = ([] if want_age or ag is None else ["age"]) + ([] if want_sex or sx is None else ["sex"])
                relaxed += ["rate_and_axis"] if name == "wider" else []
                return np.flatnonzero(ok), name, relaxed
        if not (dr <= TIERS[-1][1]).any():
            raise NoMatch("no_close_rate", f"None of our {len(self)} normal ECGs has a heart rate near yours "
                                           f"({hr:.0f} bpm), so there is no fair comparison to show.")
        raise NoMatch("no_close_axis", f"None of our {len(self)} normal ECGs is close to yours in both heart rate and "
                                       "electrical axis, so there is no fair comparison to show.")

    def find(self, z: np.ndarray, hr: float, axis: float, sex: str | None = None, age: float | None = None,
             wave: np.ndarray | None = None) -> dict:
        """The nearest candidate: {"row", "distance", "tier", "relaxed", "n_candidates"} or NoMatch.
        wave: the person's own beat, so that an ECG that is itself in the library never gets itself as its twin."""
        idx, tier, relaxed = self.candidates(hr, axis, sex, age)
        d = np.sqrt(((self.z[idx] - np.asarray(z, np.float32).reshape(1, -1)) ** 2).sum(axis=1))
        order = np.argsort(d, kind="stable")
        for k in order:
            row = int(idx[k])
            if wave is not None and same_recording(wave, self.wave(row)):
                continue
            dist = float(d[k])
            if dist > self.max_distance:
                raise NoMatch("no_close_match", "Your ECG is further from every normal ECG we have than 99 in 100 "
                                                "abnormal ones, so a comparison would mislead.", dist)
            return {"row": row, "distance": dist, "tier": tier, "relaxed": relaxed, "n_candidates": int(len(idx))}
        raise NoMatch("no_close_match", "No other normal ECG is close enough to yours to compare.")

    def wave(self, row: int) -> np.ndarray:
        return unpack(self.a["wave"][row])

    def person(self, row: int) -> dict:
        """A library record in beat.describe()'s shape."""
        num = lambda v: None if not np.isfinite(v) else float(v)
        a = self.a
        return {"ok": True, "wave": self.wave(row),
                "amps": {k: [num(v) for v in a["amps"][row, i]] for i, k in enumerate(AMPS)},
                "intervals": {k: num(v) for k, v in zip(IVS, a["intervals"][row])},
                "bounds_ms": {k: num(v) for k, v in zip(BOUNDS, a["bounds"][row])}, "unusable": {},
                "n_beats": int(a["n_beats"][row]), "ecg_id": int(a["ecg_id"][row]),
                "age": num(a["age"][row]), "sex": {0: "m", 1: "f"}.get(int(a["sex"][row])),
                "model_reads_normal": bool(a["reads_normal"][row]) if "reads_normal" in a else None}


def same_recording(a: np.ndarray, b: np.ndarray) -> bool:
    """True if two framed beats are one recording (a library ECG uploaded again): equal to within rounding."""
    m = np.isfinite(a) & np.isfinite(b)
    return bool(m.any() and np.abs(a[m] - b[m]).max() < 0.02)


def rows_to_arrays(rows: list[dict]) -> dict:
    """describe() outputs with ecg_id, age, sex -> library.npz arrays."""
    nan = lambda v: np.nan if v is None else v
    wave = np.stack([r["wave"] for r in rows])
    assert wave.shape[1:] == (LENGTH, len(LEADS))
    return {"ecg_id": np.array([r["ecg_id"] for r in rows], np.int32),
            "wave": pack(wave),
            "amps": np.array([[[nan(v) for v in r["amps"][k]] for k in AMPS] for r in rows], np.float32),
            "intervals": np.array([[nan(r["intervals"][k]) for k in IVS] for r in rows], np.float32),
            "bounds": np.array([[nan(r["bounds_ms"][k]) for k in BOUNDS] for r in rows], np.float32),
            "n_beats": np.array([r["n_beats"] for r in rows], np.int16),
            "age": np.array([nan(r["age"]) for r in rows], np.float32),
            "sex": np.array([r["sex"] for r in rows], np.int8)}
