"""The council's agreement numbers for the calls the product serves (added 21 Dec 2026, after the pre-registered run).

The registered run (results/classical/council.json) used the calls as fitted. Since 19 Dec the product never says
"unlikely" above a probability of one half (conformal.spoken), for the deep model and for the classical reader alike, so
those votes became "can't tell". This repeats the registered analysis, unchanged, on the served calls, from the run's own
votes and measurements; the bundle carries these numbers, because they describe what a visitor sees.

  python -m cardiosense_ml.classical.served <features.npz> <test_votes.npz>
      -> results/classical/council_served.json, and "council" in registry/classical-ptbxl-v1/bundle.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .. import conformal, results
from . import council
from .reader import ClassicalReader

ML = Path(__file__).resolve().parents[2]
BUNDLE = ML / "registry" / "classical-ptbxl-v1"


def probabilities(reader: ClassicalReader, x: np.ndarray) -> np.ndarray:
    return np.stack([reader.predict(row)[1] for row in x])


def run(features: str | Path, votes: str | Path, bundle: Path = BUNDLE, out: Path = ML / "results" / "classical") -> dict:
    f, z, r = np.load(features), np.load(votes), ClassicalReader(bundle)
    at = np.searchsorted(f["ecg_id"], z["ecg_id"])
    if not np.array_equal(f["ecg_id"][at], z["ecg_id"]):
        raise SystemExit("the measurements and the votes are not of the same records")
    cols = [list(map(str, z["codes"])).index(c) for c in r.codes]
    ok = f["ok"][at]
    p = np.full((len(at), len(cols)), np.nan)
    p[ok] = probabilities(r, f["x"][at][ok])
    fitted = np.full(p.shape, council.NONE, np.int8)
    fitted[ok] = conformal.predict(p[ok], r.fit)
    if not np.array_equal(fitted, z["classical"][:, cols]):  # the served model must be the one the run judged
        raise SystemExit("the bundle does not reproduce the run's own calls")
    mine, model = conformal.spoken(p, fitted), conformal.spoken(z["model_p"][:, cols], z["model"][:, cols])
    rep = council.analyse(r.codes, model, mine, z["rules"][:, cols], z["y"][:, cols], z["model_p"][:, cols], z["patient"])
    rep["rules"] = r.bundle["rules"]
    rep["calls"] = "as served: never \"unlikely\" above a probability of one half"
    rep["preregistered"] = False
    rep["votes_changed"] = {"model": int((model != z["model"][:, cols]).sum()), "classical": int((mine != fitted).sum()),
                            "findings": [c for j, c in enumerate(r.codes)
                                         if (model[:, j] != z["model"][:, cols[j]]).any() or (mine[:, j] != fitted[:, j]).any()]}
    results.write(out, "council_served", rep)
    b = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    b["council"] = rep
    (bundle / "bundle.json").write_text(json.dumps(b), encoding="utf-8")
    return rep


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2])
    print(json.dumps({"votes_changed": r["votes_changed"], **{k: r[k] for k in ("model_likely", "model_unlikely", "rates")}}, indent=1))
