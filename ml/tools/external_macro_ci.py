"""One interval per hospital for its average AUC, and the same findings at home.

The published runs give each finding's AUC an interval, but not the average's: findings on the same ECGs move together,
so their intervals cannot be combined. Here whole ECGs are resampled, every finding is scored on each resample, and the
average is taken. Home (PTB-XL fold 10) is averaged over the SAME findings as each hospital, never over all 71.
Fixed before the hospital results were read: 2000 resamples, seed 0, percentile 95%; a finding with only one class in a
resample is left out of that resample's average; the drop is home minus there, the two resampled independently.
"""
import json, os, sys
from pathlib import Path
import numpy as np
# paths from this file, not from the machine it was first written on, so the script travels with the repository
ML = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ML))
from cardiosense_ml import results
from cardiosense_ml.evidence.stats import auc_columns
N, SEED = 2000, 0
MAP = ML / "results/evidence/map"
RECORDS = ML / "results/external/records"   # the five hospitals' answers, and home's: everything this needs

def home():
    meta = json.loads((MAP / "meta.json").read_text(encoding="utf8")); codes = [s["code"] for s in meta["statements"]]
    ids = np.fromfile(MAP / "ecg_id_i32.bin", "<i4"); fold = np.fromfile(MAP / "fold_u8.bin", "u1")
    raw = np.fromfile(MAP / "labels_bits_u8.bin", "u1").reshape(len(ids), -1)
    # the evidence run's answers on PTB-XL fold 10: ecg_id, codes and p, cut from its readings.npz (4,381 ECGs of
    # folds 9 and 10). CARDIOSENSE_READINGS points at another copy, such as the whole file.
    rp = os.environ.get("CARDIOSENSE_READINGS", RECORDS / "ptbxl_fold10.npz")
    if not Path(rp).exists() or Path(rp).stat().st_size < 1000:
        raise SystemExit(f"fold-10 readings not found at {rp} (a git LFS pointer? run `git lfs pull`)")
    z = np.load(rp); pc = [str(c) for c in z["codes"]]
    pos = {int(i): k for k, i in enumerate(z["ecg_id"])}; rows = np.flatnonzero(fold == 10)
    p = z["p"][[pos[int(ids[r])] for r in rows]][:, [pc.index(c) for c in codes]]
    best = None
    for order in ("little", "big"):   # the bit order is settled by the published score, not assumed
        y = np.unpackbits(raw[rows], axis=1, bitorder=order)[:, :len(codes)]
        m = np.nanmean(auc_columns(y, p)); best = max(best or (0,), (m, order, y), key=lambda t: t[0])
    return codes, best[2], p, best[0], best[1]

def boots(y, p, seed):
    rng = np.random.default_rng(seed); out = np.empty((N, y.shape[1]), np.float32)
    for b in range(N):
        i = rng.integers(0, len(y), len(y)); out[b] = auc_columns(y[i], p[i])
    return out
ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

r5 = lambda v: round(float(v), 5)

if __name__ == "__main__":
    # external_macro_ci.py ml/results/external/records <out.json>; with no folder it only checks home
    codes, y, p, m, order = home(); point = auc_columns(y, p)
    assert abs(m - 0.938428) < 5e-4, f"home does not repeat its published macro: {m}"
    # home's averages are the served bundle's own published scores; the saved readings (which repeat them) give the ranges
    B = {q["code"]: q["test"]["auc"]
         for q in json.loads((ML / "registry/ptbxl71-combined-v1/bundle.json").read_text(encoding="utf8"))
         ["statements"] if q.get("test", {}).get("auc") is not None}
    gap = max(abs(B[c] - v) for c, v in zip(codes, point) if c in B); print("largest gap to the bundle, any finding:", r5(gap))
    H = boots(y, p, SEED); print("home macro over 71:", r5(m), ci(np.nanmean(H, 1)))
    if len(sys.argv) < 3:
        sys.exit()
    published = {k: v for f in ("external_served", "external_served_ningbo", "external_served_sph")
                 for k, v in json.loads((ML / f"results/external/{f}.json").read_text(encoding="utf8"))["datasets"].items()}
    sites = {}
    for k, name in enumerate(("georgia_us", "cpsc2018_china", "chapman_shaoxing_china", "ningbo_china", "sph_shandong_china")):
        z = np.load(next(Path(sys.argv[1]).rglob(f"{name}.npz"))); old = published[name]
        zc, a = [str(c) for c in z["codes"]], z["answered"]
        found = [c for c in old["statements"] if old["statements"][c]["auc_answered"] is not None]
        cols = [zc.index(c) for c in found]; yt, pt = z["y"][a][:, cols], z["p"][a][:, cols]
        there = auc_columns(yt, pt); T = np.nanmean(boots(yt, pt, SEED + 1 + k), 1)
        hc = [codes.index(c) for c in found]; Hs = np.nanmean(H[:, hc], 1); h = float(np.mean([B[c] for c in found])); assert abs(h - point[hc].mean()) < 1e-3
        moved = {c: [r5(old["statements"][c]["auc_answered"]), r5(v)] for c, v in zip(found, there) if abs(old["statements"][c]["auc_answered"] - v) > 5e-4}
        sites[name] = {"n_answered": int(a.sum()), "findings": found,
                       "there": {"auc": r5(there.mean()), "ci95": [r5(v) for v in ci(T)]},
                       "home": {"auc": r5(h), "ci95": [r5(v) for v in ci(Hs)]},
                       "drop": {"auc": r5(h - there.mean()), "ci95": [r5(v) for v in ci(Hs - T)]},
                       "repeats_published": {"macro_published": r5(old["macro_auc_answered"]), "answered_published": r5(old["answered"]), "answered": r5(a.mean()), "findings_that_moved": moved}}
        print(name, json.dumps({q: v for q, v in sites[name].items() if q != "findings"}))
    out = results.stamp({"what": "Each hospital's average AUC with one interval, beside home (PTB-XL fold 10) averaged over the same findings, and the drop between them.",
           "method": {"resampled": "whole ECGs", "n_boot": N, "seed": SEED, "interval": "percentile 95%", "drop": "home minus there, resampled independently"},
           "home": {"dataset": "PTB-XL fold 10", "n": len(y), "macro_over_all_71": r5(m)}, "sites": sites})
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")
