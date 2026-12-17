"""Writes api/tests/data/evidence/ (subgroups.json, failures.json, map/meta.json): synthetic, made by the real
analysis code, so the API tests do not depend on the Kaggle results. Run from the backend root:
    PYTHONPATH="ml;." python api/tests/make_evidence_fixtures.py
"""
import json
import shutil
from pathlib import Path

import numpy as np

from cardiosense_ml.evidence import failures as F
from cardiosense_ml.evidence import mapping as M
from cardiosense_ml.evidence import subgroups as S

OUT = Path(__file__).parent / "data" / "evidence"
CODES = ["1AVB", "ISC_", "NORM"]
NAMES = {"1AVB": "First degree AV block", "ISC_": "Non-specific ischaemic", "NORM": "Normal ECG"}


def main():
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random((n, 3)) < [0.1, 0.02, 0.4]).astype(np.int8)
    p = 1 / (1 + np.exp(-(4 * (y - 0.5) + rng.normal(0, 1.5, (n, 3)))))
    thr = np.tile([0.3, np.nan, 0.5], (n, 1))
    rec = {"sex": rng.choice(np.array(["female", "male"], object), n),
           "age_band": rng.choice(np.array(["<40", "40-59", "60-74", "75+"], object), n),
           "train_positives": np.array([600, 40, 7000])}
    body = S.analyse(y, p, thr, rec, CODES, NAMES, np.ones(n, bool), n_boot=20, p_light=p,
                     statement_groups={"1AVB": "CD", "ISC_": "STTC", "NORM": "NORM"})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "subgroups.json").write_text(json.dumps({"dataset": "synthetic fixture", "n_boot": 20, **body}, indent=1))

    calls = np.where(p > 0.6, 1, np.where(p < 0.2, 0, -1)).astype(np.int8)
    calls[:, 1] = -2  # a statement without calls
    cases = [{"ecg_id": i + 1, "age": int(rng.integers(20, 90)), "sex": str(rec["sex"][i]),
              "labels": {c: 100.0 for c, v in zip(CODES, y[i]) if v}, "verdict": "good", "problems": {},
              "bundle": "ptbxl71-combined", "routed_mV": None, "status": "ok", "noted_noise": False,
              "validated_by_human": True} for i in range(n)]
    st = F.analyse(CODES, NAMES, y, p, calls, thr, cases, np.where(y == 1, 100.0, np.nan), rec["train_positives"], {},
                   show=3)
    (OUT / "failures.json").write_text(json.dumps({"dataset": "synthetic fixture", "show": 3,
                                                   "reasons": list(F.REASONS),
                                                   "statements": {e["code"]: e for e in st}}, indent=1))

    fold = np.repeat(np.arange(1, 11), 40)
    sup = rng.integers(0, 5, len(fold))
    emb = (np.eye(5)[sup] @ rng.normal(size=(5, 64)) * 4 + rng.normal(size=(len(fold), 64))).astype(np.float32)
    mrec = {"ecg_id": np.arange(1, len(fold) + 1), "fold": fold, "y": np.eye(3, dtype=np.int8)[sup % 3],
            "dominant": (sup % 3).astype(np.int16), "superclass": sup.astype(np.int16),
            "age": rng.uniform(20, 95, len(fold)), "sex": rng.choice(["male", "female"], len(fold))}
    M.DIMS = 16
    tmp = OUT / "_map"
    M.build(emb, mrec, CODES, NAMES, tmp, probes={"damaged_white_noise_mV": emb[fold == 10] + 5.0},
            reducer=lambda x: (x[:, :3].astype(np.float32), "fixture"))
    (OUT / "map").mkdir(exist_ok=True)
    shutil.copy(tmp / "meta.json", OUT / "map" / "meta.json")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
