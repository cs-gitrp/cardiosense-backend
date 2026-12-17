"""Paper 1 pilot analysis: the five abstention arms on digitised D0 images, exactly as pre-registered in `tta.py`.

Written 17 Dec 2026 after the Kaggle jobs finished and BEFORE any arm was scored. Three readings of the pre-registered
text had to be made concrete; they are fixed here, before results, and reported with them:

1. Arm 1 ("|logit p - logit cut-off| of the original's p after one temperature fitted on the fold-9 originals"): the
   temperature T is one scalar fitted by NLL on every (fold-9 original image, statement) pair; the recalibrated
   probability is sigmoid(logit(p) / T) and the confidence is |logit(p) / T - logit(cut-off)|. The call itself stays
   the product's (p >= cut-off), as the rule says. A T = 1 version is reported as a sensitivity check, not a decision.
2. Images whose original gives no probabilities at all (digitiser failed, or no bundle can read it) cannot carry a
   call; they are left out of every arm alike and counted. Images the quality gate would refuse still carry their
   probabilities and call (as in the external validation: declining must not flatter the numbers); arm 3 ranks them
   as most doubtful.
3. Ties (arm 3 has three levels; arm 2 is constant when the routed bundle is a single model) are scored by the exact
   expected AURC under random tie-breaking.

Statements count per image only where the routed bundle has a cut-off for that kind of recording (lead scenario);
macro AUC-of-risk-coverage (AURC) averages over statements with at least one positive among the scored images.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tta import COPIES, parse_copy_key

EPS = 1e-6
QUALITY_RANK = {"good": 0, "usable": 1, "unreadable": 2}


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def aurc(doubt: np.ndarray, err: np.ndarray) -> float:
    """Area under the selective-risk vs coverage curve, answering least doubtful first. Exact expectation over random
    tie-breaking: inside a group of tied doubt, errors are spread evenly."""
    doubt = np.asarray(doubt, float)
    err = np.asarray(err, float)
    n = len(err)
    if n == 0:
        return float("nan")
    order = np.argsort(doubt, kind="stable")
    d, e = doubt[order], err[order]
    cum = np.empty(n)
    i, done = 0, 0.0
    while i < n:
        j = i
        while j + 1 < n and d[j + 1] == d[i]:
            j += 1
        g = j - i + 1
        rate = e[i:j + 1].sum() / g
        cum[i:j + 1] = done + rate * np.arange(1, g + 1)
        done += e[i:j + 1].sum()
        i = j + 1
    return float(np.mean(cum / np.arange(1, n + 1)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One scalar temperature by NLL over all pairs (golden-section search on log T)."""
    z, y = np.asarray(logits, float).ravel(), np.asarray(y, float).ravel()

    def nll(log_t):
        q = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, q) - y * q))

    lo, hi = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(80):
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    return float(np.exp((lo + hi) / 2))


def rank_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Arm 5: mean of the within-set ranks of two doubts (average ranks for ties)."""
    from scipy.stats import rankdata

    return (rankdata(a) + rankdata(b)) / 2


def macro_aurc(items: list[dict], arm: str, idx: np.ndarray | None = None) -> float:
    """items: one per scored image, with y, call, cutoff_mask and the arm's per-statement doubt [S]. idx: bootstrap
    selection of item positions (repeats allowed)."""
    sel = items if idx is None else [items[i] for i in idx]
    if not sel:
        return float("nan")
    y = np.stack([it["y"] for it in sel])
    call = np.stack([it["call"] for it in sel])
    mask = np.stack([it["mask"] for it in sel])
    dz = np.stack([it["doubt"][arm] for it in sel])
    out = []
    for s in range(y.shape[1]):
        m = mask[:, s]
        if not m.any() or y[m, s].sum() == 0:
            continue
        out.append(aurc(dz[m, s], (call[m, s] != y[m, s]).astype(float)))
    return float(np.mean(out)) if out else float("nan")


def paired_bootstrap(items: list[dict], a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Macro AURC of arm a minus arm b, resampling records (both variants of a record stay together)."""
    recs = sorted({it["record"] for it in items})
    pos = {r: [i for i, it in enumerate(items) if it["record"] == r] for r in recs}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(recs), len(recs))
        idx = np.concatenate([pos[recs[k]] for k in pick])
        diffs.append(macro_aurc(items, a, idx) - macro_aurc(items, b, idx))
    diffs = np.asarray(diffs)
    point = macro_aurc(items, a) - macro_aurc(items, b)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci": [float(lo), float(hi)], "n_boot": n_boot, "n_records": len(recs)}


# ---------------------------------------------------------------- reading the digitised signals through the product

def read_one(reg, sig: np.ndarray, fs: float = 500.0) -> dict:
    """One digitised signal [T, 12] in mV, read by the served Registry. Returns probabilities, member probabilities,
    the cut-offs of the routed bundle for this kind of recording, the quality verdict and the bundle name."""
    from ..diagnose import analysed_part, lead_scenario
    from ..io.ecg import ECG, ECGInputError

    # The digitised page goes to the Registry as it is, NaN where a lead was not printed (a 3x4 printout prints
    # each lead for 2.5 s, so ~69% of the grid is empty by design). The file-upload checks (io.ecg.build) refuse
    # more than 20% missing samples and are not part of the served Registry the rule names (fixed 17 Dec, before
    # scoring: the first run refused every image at that check).
    if not np.isfinite(sig).any():
        return {"error": "input: no samples"}
    ecg = ECG(signal=np.asarray(sig, np.float32), fs=fs, source="digitised image")
    try:
        m, routed = reg.choose(ecg)
    except Exception as e:  # no bundle can read it
        return {"error": f"route: {type(e).__name__}: {e}"}
    try:
        p, _ = m.probabilities(ecg)
    except ECGInputError as e:
        return {"error": f"model: {e}", "bundle": m.bundle["name"]}
    from ..evaluate import sigmoid

    members = []
    for mem in m.members:
        x, _ = m._member_input(mem, ecg)
        out = m._raw(mem, x)
        if mem.get("output") == "logits":
            out = sigmoid(out / np.asarray(mem["temperatures"], float))
        members.append(out)
    r = m(ecg, routed)
    part = analysed_part(ecg, m.spec["max_seconds"])
    scen = lead_scenario(part)
    b = m.bundle
    nums = b["statements"] if scen == "full" else ((b["test"].get("by_scenario") or {}).get(scen) or {}).get("statements")
    cut = np.array([(n or {}).get("threshold") if nums else None for n in (nums or [None] * len(p))], dtype=object)
    q = (r.get("quality") or {}).get("verdict")
    return {"p": np.asarray(p, float), "members": np.asarray(members, float), "cutoff": cut, "quality": q,
            "status": r["status"], "bundle": b["name"], "scenario": scen, "codes": [s["code"] for s in b["statements"]]}


def build_items(readings: dict[str, dict], labels: dict[str, dict], folds: dict[str, int], codes: list[str],
                temperature: float | None) -> tuple[list[dict], dict]:
    """Group the K readings of each image into one scored item with the five arms' doubts. readings: copy key ->
    read_one output. labels: record id -> {code: 0/1}. folds: record id -> PTB-XL fold."""
    by_image: dict[str, dict[int, dict]] = {}
    for k, r in readings.items():
        base, c = parse_copy_key(k)
        by_image.setdefault(base, {})[c] = r
    items, skipped = [], {"original_unread": 0}
    S = len(codes)
    for base, copies in sorted(by_image.items()):
        rec = base.rsplit("_", 1)[0]  # D0_000112_04 -> D0_000112
        orig = copies.get(0)
        if orig is None or "p" not in orig:
            skipped["original_unread"] += 1
            continue
        p = orig["p"]
        cut = orig["cutoff"]
        mask = np.array([c is not None for c in cut])
        cutf = np.array([float(c) if c is not None else 0.5 for c in cut])
        call = (p >= cutf).astype(int)
        y = np.array([labels[rec].get(c, 0) for c in codes], int)
        t = temperature if temperature else 1.0
        conf1 = np.abs(logit(p) / t - logit(cutf))
        conf1_t1 = np.abs(logit(p) - logit(cutf))
        sd_members = orig["members"].std(axis=0) if len(orig["members"]) > 1 else np.zeros(S)
        qr = QUALITY_RANK.get(orig["quality"], 2)
        all_read = all(c in copies and "p" in copies[c] for c in range(COPIES))
        if all_read:
            sd_tta = np.stack([logit(copies[c]["p"]) for c in range(COPIES)]).std(axis=0)
        else:
            sd_tta = np.full(S, np.inf)
        items.append({"key": base, "record": rec, "fold": folds[rec], "variant": base.rsplit("_", 1)[1], "y": y,
                      "call": call, "mask": mask, "bundle": orig["bundle"], "all_copies_read": all_read,
                      "doubt": {"arm1": -conf1, "arm1_t1": -conf1_t1, "arm2": sd_members, "arm3": np.full(S, float(qr)),
                                "arm4": sd_tta}})
    return items, skipped


def add_arm5(items: list[dict]) -> None:
    """Arm 5 per statement: mean of the within-set ranks of arms 1 and 4. Call it on exactly the set being scored
    (fold 10 for the decision)."""
    if not items:
        return
    a1 = np.stack([it["doubt"]["arm1"] for it in items])
    a4 = np.stack([it["doubt"]["arm4"] for it in items])  # inf (a copy unread) ranks as most doubtful
    r5 = np.stack([rank_mean(a1[:, s], a4[:, s]) for s in range(a1.shape[1])], axis=1)
    for i, it in enumerate(items):
        it["doubt"]["arm5"] = r5[i]


def to_json(obj) -> str:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    return json.dumps(obj, default=conv, indent=1)


def load_signals(dirs: list[str | Path]) -> dict[str, np.ndarray]:
    out = {}
    for d in dirs:
        for f in sorted(Path(d).rglob("*.npz")):
            z = np.load(f)
            for k in z.files:
                out[k] = z[k]
    return out
