"""Run the Paper 1 pilot analysis (rules: cardiosense_ml/vision/tta.py and tta_analysis.py).

python ml/tools/tta_pilot.py <signals dir>... --ptbxl <folder with ptbxl_database.csv> --out ml/results/paper1_pilot_tta.json
Readings are cached next to --out (.readings.pkl) so the scoring can be rerun without re-reading.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardiosense_ml.data.ptbxl import PTBXL  # noqa: E402
from cardiosense_ml.diagnose import Registry  # noqa: E402
from cardiosense_ml.vision import tta_analysis as ta  # noqa: E402

SERVED = ["ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1", "ptbxl71-combined-wander-v1",
          "ptbxl71-light-wander-v1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("signals", nargs="+")
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    cache = out.with_suffix(".readings.pkl")
    t0 = time.time()
    if cache.exists():
        readings = pickle.loads(cache.read_bytes())
    else:
        reg = Registry([ROOT / "registry" / n for n in SERVED])
        sig = ta.load_signals(a.signals)
        readings = {}
        for i, (k, x) in enumerate(sorted(sig.items())):
            readings[k] = ta.read_one(reg, x)
            if i % 100 == 0:
                print(f"{i}/{len(sig)} read, {time.time() - t0:.0f} s", flush=True)
        cache.write_bytes(pickle.dumps(readings))
    db = PTBXL.load(a.ptbxl)
    lab_df, _ = db.labels("all")
    codes = next(r["codes"] for r in readings.values() if "codes" in r)
    recs = {k.rsplit("_", 2)[0] for k in readings}  # D0_000112_04_t0 -> D0_000112
    labels, folds = {}, {}
    for r in recs:
        eid = int(r.split("_")[1])
        row = lab_df.loc[eid] if eid in lab_df.index else None
        labels[r] = {c: int(row[c]) if row is not None and c in row.index else 0 for c in codes}
        folds[r] = int(db.meta.loc[eid, "strat_fold"])
    # arm 1's temperature: one scalar on every (fold-9 original, statement) pair
    z9, y9 = [], []
    for k, r in readings.items():
        base = k.rsplit("_t", 1)[0]
        rec = base.rsplit("_", 1)[0]
        if k.endswith("_t0") and folds[rec] == 9 and "p" in r:
            z9.append(ta.logit(r["p"]))
            y9.append([labels[rec][c] for c in codes])
    T = ta.fit_temperature(np.concatenate(z9), np.concatenate(y9))
    items, skipped = ta.build_items(readings, labels, folds, codes, T)
    report = {"rules": "cardiosense_ml/vision/tta.py + tta_analysis.py (commit 3a72529, before scoring)",
              "temperature_fold9": T, "skipped": skipped, "by_fold": {}}
    for fold in (10, 9):
        sub = [it for it in items if it["fold"] == fold]
        ta.add_arm5(sub)
        arms = ["arm1", "arm1_t1", "arm2", "arm3", "arm4", "arm5"]
        res = {"n_images": len(sub), "n_records": len({it["record"] for it in sub}),
               "all_copies_read": int(sum(it["all_copies_read"] for it in sub)),
               "bundles": {b: sum(it["bundle"] == b for it in sub) for b in sorted({it["bundle"] for it in sub})},
               "aurc": {arm: ta.macro_aurc(sub, arm) for arm in arms},
               "aurc_by_variant": {v: {arm: ta.macro_aurc([it for it in sub if it["variant"] == v], arm)
                                       for arm in ["arm1", "arm4", "arm5"]} for v in ("04", "06")}}
        if fold == 10:
            res["bootstrap"] = {f"{x}_minus_arm1": ta.paired_bootstrap(sub, x, "arm1", a.n_boot) for x in ("arm4", "arm5")}
        report["by_fold"][fold] = res
    b = report["by_fold"][10]["bootstrap"]
    report["decision_fold10"] = ("GO (D0)" if any(v["ci"][1] < 0 for v in b.values()) else "NO-GO")
    report["seconds"] = round(time.time() - t0)
    out.write_text(ta.to_json(report))
    print(ta.to_json(report))


if __name__ == "__main__":
    main()
