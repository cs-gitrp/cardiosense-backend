"""ADDED LATER (19 Dec 2026, after the pre-registration and not part of it; a description that decides nothing).

On the day this ran, 45 of the 71 findings lost the word "likely" to "possible", because most of those calls were false
alarms (evidence/calls.py). This asks, for those findings and for the ones that kept the word: when the deep model calls a
finding likely and the classical reader agrees, is the call right more often?

  python -m cardiosense_ml.classical.worded <folder with test_votes.npz> <call_accuracy.json> <out folder>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .. import results
from . import council


def table(y, model, classical, cols, W) -> dict:
    y = y[:, cols].astype(bool)
    m, c = model[:, cols] == council.YES, classical[:, cols]
    out, boots = {}, {}
    for name, g in (("all", m), ("classical_likely", m & (c == council.YES)), ("classical_cant_tell", m & (c == council.NONE)),
                    ("classical_unlikely", m & (c == council.NO))):
        out[name], boots[name] = council._share((g & y).sum(1), g.sum(1), W)
    if out["classical_likely"]["share"] is not None:
        out["gain_over_all"] = {"value": council._r(out["classical_likely"]["share"] - out["all"]["share"]),
                                "ci95": council._ci(boots["classical_likely"] - boots["all"])}
    return out


def run(votes: str | Path, words: str | Path, out: str | Path, n_boot: int = 2000) -> dict:
    z = np.load(votes)
    word = {c: s["word"] for c, s in json.loads(Path(words).read_text())["statements"].items()}
    codes, W = [str(c) for c in z["codes"]], council.patient_weights(z["patient"], n_boot)
    possible = np.array([word[c] == "possible" for c in codes])
    rep = {"added_later": True, "preregistered": False, "resamples": n_boot,
           "possible_findings": sum(w == "possible" for w in word.values()),
           "possible_without_a_classical_model": sorted(c for c, w in word.items() if w == "possible" and c not in codes)}
    for name, rows in (("modelled", np.ones(len(codes), bool)), ("shown", z["shown"])):
        for w, sel in (("possible", possible & rows), ("likely", ~possible & rows)):
            cols = np.flatnonzero(sel)
            rep[f"{w}_{name}"] = {"findings": [codes[j] for j in cols], **table(z["y"], z["model"], z["classical"], cols, W)}
    rep["per_possible_finding"] = {codes[j]: {"shown": bool(z["shown"][j]), **{k: v for k, v in table(
        z["y"], z["model"], z["classical"], [j], W).items() if k != "gain_over_all"}} for j in np.flatnonzero(possible)}
    results.write(out, "council_possible_findings", rep)
    return rep


if __name__ == "__main__":
    r = run(Path(sys.argv[1]) / "test_votes.npz", sys.argv[2], sys.argv[3])
    print(json.dumps({k: v for k, v in r.items() if k != "per_possible_finding"}, indent=1))
