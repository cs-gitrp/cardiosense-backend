"""How often each call is right, per finding: "when CardioSense says likely, how often did the cardiologists agree?"

  python -m cardiosense_ml.evidence.calls --meta <ptbxl meta> --extract <readings.npz folder>
      -> results/evidence/call_accuracy.json

PTB-XL fold 10 read through the served path (extract.py), judged on the calls the product shows. A description of
readings that already existed (19 Dec 2026), not a pre-registered test, and used for no choice. Rules:

* likely: share of "likely" calls whose statement the record carries. unlikely: share whose statement it lacks.
* Fewer than MIN_CALLS calls: too few to judge, the share is null. 95% Wilson intervals; a patient with several
  ECGs counts once per ECG, so the intervals are a little narrow.
* These shares depend on how common a finding is. PTB-XL's patients came to a clinic; among healthy people the same
  "likely" is wrong more often.
* The truth here is the PTB-XL label, which can be wrong or leave a finding out.

The wording rule (written 19 Dec 2026). The conformal promise behind "likely" limits false alarms per ECG without the
finding (0.5%), so for a rare finding most "likely" calls can still be wrong. In plain words "likely" means more often
right than wrong, so:

* A finding keeps the word "likely" only if, on fold 9 (calibration), it was called likely at least MIN_CALLS times and
  at least half of those calls were right. Every other finding's "likely" is worded "possible".
* The call itself, and every promise made about it, stays as it is: only the word and what is said beside it change. A
  possible finding is still shown, because a rare one (complete heart block) may matter most.
* Decided on fold 9, reported on fold 10. Half is the meaning of the word, not a tuned number. Not blind: fold 10's
  shares per finding had been seen when the rule was written; they are the reason for it.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .extract import CALL_CODE

MIN_CALLS = 10
LIKELY, UNLIKELY, CANT_TELL = CALL_CODE["likely"], CALL_CODE["unlikely"], CALL_CODE["can't tell"]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def share(right: int, n: int) -> dict:
    few = n < MIN_CALLS
    return {"calls": n, "right": right, "share": None if few else round(right / n, 4),
            "ci95": None if few else wilson(right, n)}


def analyse(codes: list[str], names: dict, y: np.ndarray, calls: np.ndarray) -> dict:
    """y: [records, statements] labels; calls: the same shape, in extract.CALL_CODE (a refused reading has no call)."""
    y = y.astype(bool)
    out = {}
    for j, c in enumerate(codes):
        yes, no, unsure = (calls[:, j] == v for v in (LIKELY, UNLIKELY, CANT_TELL))
        t = y[:, j]
        out[c] = {"code": c, "name": names.get(c, c), "positives": int(t.sum()),
                  "likely": share(int((yes & t).sum()), int(yes.sum())),
                  "unlikely": share(int((no & ~t).sum()), int(no.sum())),
                  "cant_tell": {"calls": int(unsure.sum()), "had_it": int((unsure & t).sum())}}
    return out


def word(likely: dict) -> str:
    """The word a finding's "likely" call has earned, from its calibration calls (the wording rule above)."""
    return "likely" if likely["calls"] >= MIN_CALLS and likely["right"] / likely["calls"] >= 0.5 else "possible"


def build(meta_root, extract_dir, bundle_dir, out: str | Path | None = None) -> dict:
    from .build import bundle_info, records
    from .subgroups import load_readings

    info = bundle_info(bundle_dir)
    r, _ = load_readings(extract_dir)
    rec = records(meta_root, info["codes"], r["ecg_id"])
    f9, f10 = rec["fold"] == 9, rec["fold"] == 10
    y, calls = rec["y"][f10], r["calls"][f10]
    statements = analyse(info["codes"], info["names"], y, calls)
    for c, v in analyse(info["codes"], info["names"], rec["y"][f9], r["calls"][f9]).items():
        statements[c]["word"] = word(v["likely"])
        statements[c]["fold9_likely"] = {k: v["likely"][k] for k in ("calls", "right")}
    groups = {}
    for w in ("likely", "possible"):
        ls = [s["likely"] for s in statements.values() if s["word"] == w]
        groups[w] = {"findings": len(ls), **share(sum(v["right"] for v in ls), sum(v["calls"] for v in ls))}
    yes, no = calls == LIKELY, calls == UNLIKELY
    report = {"dataset": "PTB-XL 1.0.3 fold 10, read through the served path", "n": int(f10.sum()),
              "model": "ptbxl71-combined and its wander twin", "min_calls": MIN_CALLS, "preregistered": False,
              "all": {"likely": share(int((yes & (y == 1)).sum()), int(yes.sum())),
                      "unlikely": share(int((no & (y == 0)).sum()), int(no.sum()))},
              "wording": {"rule": "ml/cardiosense_ml/evidence/calls.py docstring (decided on fold 9, at least half right)",
                          "fold10": groups},
              "statements": statements}
    if out is not None:
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


@lru_cache(maxsize=1)
def shipped() -> dict | None:
    """results/evidence/call_accuracy.json, or None when this server does not have it (then nothing claims counts)."""
    path = Path(__file__).resolve().parents[2] / "results" / "evidence" / "call_accuracy.json"
    return json.loads(path.read_text()) if path.exists() else None


def earned(code: str, model: str | None) -> dict:
    """{"word", "right", "calls", ...} for one finding as read by `model` (see in_testing); "possible" when unknown."""
    d = in_testing(shipped() or {"statements": {}}, {"model": {"name": model}, "statements": [{"code": code}]})
    return d["statements"][0]["in_testing"]


def in_testing(report: dict, diagnosis: dict) -> dict:
    """diagnosis with "in_testing" on every statement: the word its "likely" has earned and how often it was right.
    The counts belong to the combined bundle and its wander twin, the only ones read this way: for a reading by another
    bundle the word still applies (a finding too rare to trust there is no easier from fewer leads) and the counts are
    null. Never changes a call or any other field; a statement the report does not know is "possible"."""
    if not diagnosis.get("statements"):
        return diagnosis
    measured = str((diagnosis.get("model") or {}).get("name", "")).startswith("ptbxl71-combined")
    out = []
    for st in diagnosis["statements"]:
        e = report["statements"].get(st["code"])
        n = e["likely"] if e and measured else {}
        out.append({**st, "in_testing": {"word": e["word"] if e else "possible",
                                         **{k: n.get(k) for k in ("right", "calls", "share", "ci95")}}})
    return {**diagnosis, "statements": out}


def main(argv=None) -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--bundle", default=str(root / "registry" / "ptbxl71-combined-v1"))
    ap.add_argument("--out", default=str(root / "results" / "evidence" / "call_accuracy.json"))
    a = ap.parse_args(argv)
    r = build(a.meta, a.extract, a.bundle, a.out)
    print(r["all"])


if __name__ == "__main__":
    main()
