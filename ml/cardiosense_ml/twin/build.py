"""Builds, calibrates and validates the library behind the normal twin.

PRE-REGISTRATION (written 19 Dec 2026, before any record was processed; not changed after results)
=================================================================================================

What the twin is: another person's real, normal ECG, the nearest to this one at a similar rate and axis. It is not a
prediction of what this person's heart would look like.

1. Every PTB-XL 1.0.3 record is measured the way the API measures an upload (extract(): 500 Hz signal ->
   measure_learned, quality, criteria, twin/beat.describe).

2. The library (folds 1-8 only; fold 9 calibrates, fold 10 reports, and the three share no patients). A record enters if
   LABEL RULE  NORM at likelihood 100; no other statement except SR, STACH, SBRAD or SARRH (sinus rhythms: none changes
               the shape of a beat); nothing written in PTB-XL's extra_beats or pacemaker columns;
   SIGNAL RULE our quality verdict is "good", all 12 leads usable, at least 5 beats in the median beat;
   MEASURED    nothing marked "check"; P waves present (probability >= 0.5); PR 120-200 ms; QRS 60-109 ms; Bazett QTc
               350-449 ms (women 350-459; sex is always known in PTB-XL); QRS axis -30 to 90 degrees; none of the
               textbook criteria (criteria.py) met.
   The model's opinion is never used to choose a library record (it is checked below instead).

3. Search: library.TIERS and library.Library.find (rate, axis, sex, age, then the nearest embedding).
   max_distance = the 99th percentile of the twin distance over fold-9 ABNORMAL records (no NORM statement).

4. Which differences are pointed at: compare.py. Calibrated on the fold-9 records that meet the LABEL and SIGNAL rules
   (not the MEASURED one, which would make normal variation look smaller than it is), each against its own twin. The
   four segments share a 5% rate, so about 5% of normal ECGs should get any highlight.

5. Validation on fold 10, read once, sex and age given as PTB-XL has them.
   Population A: no NORM statement, at least one diagnostic statement, a median beat that can be read.
   V1 availability   a twin is found for at least 90% of A.
   V2 reads normal   at least 95% of A's twins are read as normal by the served product (Registry of five bundles, the
                     library record as an upload): NORM flagged and no statement outside the library's five called
                     "likely". The library's folds trained the models, so this is an in-sample check; the same share
                     among fold-9 and fold-10 records meeting the library rule (out of sample) is reported next to it.
   V3 match          rate within 10 bpm and axis within 20 degrees (of the axis moved into the normal range) for at
                     least 90% of A's twins.
   V4 segment        the segment the label is about is highlighted (notable) in at least this share of its records:
                       BBB   CRBBB or CLBBB                                  QRS        80%
                       1AVB  1AVB, P waves comparable                        P          80%
                       LVH   LVH                                             QRS        60%
                       STTC  STD_, ISC_, ISCxx, INJxx, INVT, NDT, NT_, TAB_,
                             LOWT or STE_, without BBB or LVH                ST or T    60%
                     LVH and STTC ask for less because those labels rest on voltage sums, history or minor changes that
                     can lie inside normal variation. Records count in every group whose labels they carry.
   V5 false highlights   at most 7.5% of fold-10 records meeting the LABEL and SIGNAL rules get any highlight (5% by
                     design, with room for about 640 records).
   Reported, not targets: how often the target segment has the highest score among records in that group alone; the
   same numbers with sex and age withheld; end to end (nothing highlighted when the product reads the ECG as normal);
   distances; and a RANDOM candidate of the same tier in place of the nearest (does the embedding search add anything:
   share highlighted in the segments the label is not about).
   Consequence: retrieval ships whatever the result. If V4 fails for a group or V5 fails, the product does not point at
   that group's segment (V5: at any segment) and gives only the measured numbers; FINDINGS states the failure.

   AMENDMENT (19 Dec 2026, before the extraction job had produced anything): the consequence of a V4 failure, put right.
   V4 measures misses, not false pointing, so switching a segment off would be the wrong cure. If V4 fails for a group,
   the product still marks what is larger than normal variation, but never says that the twin shows that finding, and
   says that no highlight does not mean no finding. Only a V5 failure switches the highlights off. Targets unchanged.

Data: PTB-XL 1.0.3, Wagner et al., Scientific Data 2020, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..evidence import labels as L
from . import compare as C
from .library import (CARD_FILE, IVS, LIBRARY_FILE, TIERS, VERSION, Library, NoMatch, axis_difference, clamp_axis,
                      rows_to_arrays)
from .reading import NORMAL_CODES, p_comparable, reads_normal
from .. import results

ML = Path(__file__).resolve().parents[2]
BBB = ("CRBBB", "CLBBB")
STTC = ("STD_", "ISC_", "ISCAL", "ISCAN", "ISCAS", "ISCIL", "ISCIN", "ISCLA", "INJAL", "INJAS", "INJIL", "INJIN",
        "INJLA", "INVT", "NDT", "NT_", "TAB_", "LOWT", "STE_")
# group -> (segments its labels are about, share of records that must be highlighted there)
GROUPS = {"BBB": (("QRS",), 0.80), "1AVB": (("P",), 0.80), "LVH": (("QRS",), 0.60), "STTC": (("ST", "T"), 0.60)}
V1_MIN, V2_MIN, V3_MIN, V5_MAX = 0.90, 0.95, 0.90, 0.075
PTBXL_CITE = ("PTB-XL 1.0.3 (Wagner et al., Scientific Data 2020), CC BY 4.0, "
              "https://physionet.org/content/ptb-xl/1.0.3/")


# ------------------------------------------------------------------------------------------------ 1. extraction
def describe_record(args) -> dict:
    """args: (ecg_id, record path, sex "m"/"f"/None, age). One record, measured as an upload is."""
    ecg_id, path, sex, age = args
    from .. import criteria
    from ..delineation.measure_learned import measure_learned
    from ..evidence.extract import ptbxl_ecg
    from ..measure import quality
    from .beat import describe, p_probability

    try:
        sig, fs = criteria.measurement_signal(ptbxl_ecg(path))
        m = measure_learned(sig, int(fs))
        q = quality(sig, int(fs))
        d = describe(sig, fs, m, q)
        met = [r["rule"] for r in criteria.read(sig, fs, m, q, sex=sex, age=age)["rules"] if r["status"] == "met"]
        return {"ecg_id": ecg_id, "ok": d["ok"], "reason": d.get("reason"), "d": d if d["ok"] else None,
                "verdict": q["verdict"], "check": list(m.get("check") or []), "p_prob": p_probability(m),
                "qtcb": m.get("qtc_bazett_ms") if m.get("ok") else None, "met": met}
    except Exception as e:  # counted, never silently dropped
        return {"ecg_id": ecg_id, "ok": False, "reason": f"{type(e).__name__}: {e}"[:160], "d": None, "verdict": None,
                "check": [], "p_prob": None, "qtcb": None, "met": []}


def label_rule(meta) -> np.ndarray:
    ok = meta["scp_codes"].apply(lambda s: s.get("NORM") == 100 and set(s) <= NORMAL_CODES)
    return (ok & meta["extra_beats"].isna() & meta["pacemaker"].isna()).to_numpy(bool)


def extract(ptbxl_root, out, workers: int = 4, limit: int | None = None) -> dict:
    """Every PTB-XL record -> out/beats.npz (library arrays for the records with a beat) and out/records.json."""
    out, root = Path(out), Path(ptbxl_root)
    out.mkdir(parents=True, exist_ok=True)
    meta, _ = L.load_meta(root)
    if limit:
        meta = meta.groupby("strat_fold", group_keys=False).head(limit)
    sx = lambda s: {"male": "m", "female": "f"}.get(L.sex_name(s))
    jobs = [(int(i), str(root / r.filename_hr), sx(r.sex), None if not np.isfinite(r.age) else float(min(r.age, 90)))
            for i, r in meta.iterrows()]  # PTB-XL stores ages over 89 as 300
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(describe_record, jobs, chunksize=16))
    age = {j[0]: j[3] for j in jobs}
    rows = [{**r["d"], "ecg_id": r["ecg_id"], "age": age[r["ecg_id"]], "sex": int(meta.loc[r["ecg_id"], "sex"])}
            for r in res if r["ok"]]
    np.savez_compressed(out / "beats.npz", **rows_to_arrays(rows))
    side = [{**{k: r[k] for k in ("ecg_id", "ok", "reason", "verdict", "check", "p_prob", "qtcb", "met")},
             "unusable": list((r["d"] or {}).get("unusable", {}))} for r in res]
    (out / "records.json").write_text(json.dumps(side))
    reasons: dict[str, int] = {}
    for r in res:
        if not r["ok"]:
            reasons[str(r["reason"])[:80]] = reasons.get(str(r["reason"])[:80], 0) + 1
    rep = {"n": len(res), "with_beat": len(rows), "no_beat": reasons, "seconds": round(time.time() - t0)}
    (out / "extract_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def statements_of(codes, calls, flagged) -> list[dict]:
    """evidence/extract.py's stored codes back to the API's words."""
    word = {1: "likely", 0: "unlikely", -1: "can't tell", -2: None}
    return [{"code": c, "call": word[int(k)], "flagged": bool(f == 1)} for c, k, f in zip(codes, calls, flagged)]


def serve_candidates(ptbxl_root, bundle_dirs: dict, out, workers: int = 4, limit: int | None = None) -> dict:
    """The served reading of every folds 1-8 record that meets the label rule, for V2."""
    from ..evidence.extract import _init, _served_one

    meta, _ = L.load_meta(ptbxl_root)
    meta = meta[label_rule(meta) & (meta.strat_fold <= 8).to_numpy()]
    if limit:
        meta = meta.head(limit)
    bundle = json.loads((Path(bundle_dirs["ptbxl71-combined-v1"]) / "bundle.json").read_text())
    codes = [s["code"] for s in bundle["statements"]]
    jobs = [(int(i), str(Path(ptbxl_root) / meta.loc[i, "filename_hr"])) for i in meta.index]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(bundle_dirs, None, None)) as pool:
        rows = list(pool.map(_served_one, jobs, chunksize=4))
    side = {}
    for r in rows:
        if "error" in r:
            side[r["ecg_id"]] = {"error": r["error"]}
            continue
        st = statements_of(codes, r["calls"], r["flagged"])
        side[r["ecg_id"]] = {"status": r["status"], "reads_normal": reads_normal({"status": r["status"], "statements": st}),
                             "likely": [s["code"] for s in st if s["call"] == "likely"]}
    (Path(out) / "library_readings.json").write_text(json.dumps(side))
    return {"n": len(side), "errors": sum("error" in v for v in side.values())}


# ------------------------------------------------------------------------------------------------ 2. the library
class Data:
    """The extraction, the labels, the served fold 9-10 readings and the map's embeddings, side by side."""

    def __init__(self, extract_dir, meta_root, map_dir, readings_dir=None):
        self.meta, scp = L.load_meta(meta_root)
        self.diagnostic = set(scp.index[scp["diagnostic"] == 1]) - {"NORM"}
        self.b = dict(np.load(Path(extract_dir) / "beats.npz"))
        rec = {r["ecg_id"]: r for r in json.loads((Path(extract_dir) / "records.json").read_text())}
        ids = self.b["ecg_id"]
        m = self.meta.loc[ids]
        rr = [rec[int(i)] for i in ids]
        self.fold = m["strat_fold"].to_numpy()
        self.codes = [set(s) for s in m["scp_codes"]]
        self.label_ok = label_rule(m)
        self.signal_ok = np.array([r["verdict"] == "good" and not r["unusable"] for r in rr]) & (self.b["n_beats"] >= 5)
        num = lambda key: np.array([np.nan if r[key] is None else r[key] for r in rr], float)
        self.p_prob, qtcb = num("p_prob"), num("qtcb")
        iv = {k: self.b["intervals"][:, j] for j, k in enumerate(IVS)}
        with np.errstate(invalid="ignore"):
            self.measured_ok = (
                np.array([not r["check"] and not r["met"] for r in rr]) & (self.p_prob >= 0.5)
                & (iv["pr_ms"] >= 120) & (iv["pr_ms"] <= 200) & (iv["qrs_ms"] >= 60) & (iv["qrs_ms"] < 110)
                & (qtcb >= 350) & (qtcb < np.where(self.b["sex"] == 1, 460, 450))
                & (iv["axis_deg"] >= -30) & (iv["axis_deg"] <= 90))
        self._load_map(Path(map_dir))
        self.everyone = Library.from_arrays(self.b, self.map_ids, self.map_z)  # person(row) for any record
        self.served: dict[int, dict] = {}
        if readings_dir is not None:
            self._load_readings(Path(readings_dir))

    def _load_map(self, d: Path):
        from ..evidence import mapping

        mj = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        q = np.fromfile(d / "embeddings_int8.bin", np.int8).reshape(mj["files"]["embeddings_int8.bin"]["shape"])
        scale, offset = (np.asarray(mj["quantisation"][k], np.float32) for k in ("scale", "offset"))
        self.map_ids = np.fromfile(d / "ecg_id_i32.bin", "<i4")
        self.map_z = mapping.dequantise(q, scale, offset)
        self.map_row = {int(e): i for i, e in enumerate(self.map_ids)}

    def _load_readings(self, d: Path):
        r = np.load(d / "readings.npz")
        codes = [str(c) for c in r["codes"]]
        status = {m["ecg_id"]: m["status"] for m in json.loads((d / "readings_meta.json").read_text())}
        calls, flagged = r["calls"], r["flagged"]
        for i, e in enumerate(r["ecg_id"]):
            self.served[int(e)] = {"status": status[int(e)], "statements": statements_of(codes, calls[i], flagged[i])}

    def library_mask(self) -> np.ndarray:
        return self.label_ok & self.signal_ok & self.measured_ok & (self.fold <= 8)

    def library(self, cal=None, max_distance=np.inf) -> Library:
        k = np.flatnonzero(self.library_mask())
        return Library.from_arrays({n: v[k] for n, v in self.b.items()}, self.map_ids, self.map_z, cal, max_distance)

    def normal_rows(self, fold: int) -> np.ndarray:
        return np.flatnonzero((self.fold == fold) & self.label_ok & self.signal_ok)

    def abnormal_rows(self, fold: int, diagnostic: bool = False) -> np.ndarray:
        ok = np.array(["NORM" not in c and (not diagnostic or bool(c & self.diagnostic)) for c in self.codes])
        return np.flatnonzero((self.fold == fold) & ok)

    def p_ok(self, row: int) -> bool:
        pr, pp = float(self.b["intervals"][row, IVS.index("pr_ms")]), float(self.p_prob[row])
        return p_comparable(pr, pp if np.isfinite(pp) else None, self.served.get(int(self.b["ecg_id"][row])))


# ------------------------------------------------------------------------------------------------ 3-4. calibration
def twin_of(data: Data, lib: Library, row: int, demographics: bool = True, rng=None) -> dict:
    """find() for one extracted record (rng: a random candidate of the tier instead of the nearest). Raises NoMatch."""
    p = data.everyone.person(row)
    hr, axis = p["intervals"]["heart_rate_bpm"], p["intervals"]["axis_deg"]
    if hr is None or axis is None:
        raise NoMatch("not_measured", "heart rate or axis not measured")
    if p["ecg_id"] not in data.map_row:
        raise NoMatch("no_embedding", "no embedding")
    z = data.map_z[data.map_row[p["ecg_id"]]]
    sex, age = (p["sex"], p["age"]) if demographics else (None, None)
    if rng is None:
        return lib.find(z, hr, axis, sex, age)
    idx, tier, relaxed = lib.candidates(hr, axis, sex, age)
    r = int(rng.choice(idx))
    return {"row": r, "distance": float(np.linalg.norm(lib.z[r] - z)), "tier": tier, "relaxed": relaxed,
            "n_candidates": len(idx)}


def calibrate(data: Data, lib: Library) -> dict:
    """Fold 9: the usual variation between normal people and their twins, and the largest acceptable distance."""
    pairs, lost = [], 0
    for r in data.normal_rows(9):
        try:
            t = twin_of(data, lib, r)
        except NoMatch:
            lost += 1
            continue
        pairs.append(C.raw_differences(data.everyone.person(r), lib.person(t["row"]), data.p_ok(r)))
    dist = []
    abnormal = data.abnormal_rows(9)
    for r in abnormal:
        try:
            dist.append(twin_of(data, lib, r)["distance"])
        except NoMatch:
            pass
    return {**C.calibrate(pairs), "normal_without_twin": lost, "n_abnormal": int(len(abnormal)),
            "max_distance": float(np.percentile(dist, 99)),
            "distance_percentiles": {str(p): round(float(np.percentile(dist, p)), 3) for p in (5, 25, 50, 75, 95, 99)}}


# ------------------------------------------------------------------------------------------------ 5. validation
def share(k: int, n: int) -> dict:
    """k of n with a 95% Wilson interval."""
    if n == 0:
        return {"k": 0, "n": 0, "share": None, "ci95": None}
    z, p = 1.959964, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"k": int(k), "n": int(n), "share": round(p, 4),
            "ci95": [round(float(mid - half), 4), round(float(mid + half), 4)]}


def groups_of(codes: set) -> list[str]:
    g = [n for n, hit in (("BBB", codes & set(BBB)), ("1AVB", codes & {"1AVB"}), ("LVH", codes & {"LVH"})) if hit]
    if codes & set(STTC) and not codes & {*BBB, "LVH"}:
        g.append("STTC")
    return g


def run(data: Data, lib: Library, rows, demographics=True, rng=None) -> list[dict]:
    out = []
    for r in rows:
        you = data.everyone.person(r)
        item = {"row": int(r), "ecg_id": you["ecg_id"], "codes": data.codes[r]}
        try:
            t = twin_of(data, lib, r, demographics, rng)
        except NoMatch as e:
            out.append({**item, "found": False, "why": e.code})
            continue
        tw, pk = lib.person(t["row"]), data.p_ok(r)
        c = C.compare(you, tw, lib.cal, pk)
        iv, ti = you["intervals"], tw["intervals"]
        out.append({**item, **t, "found": True, "twin": tw["ecg_id"], "p_ok": pk, "same_sex": you["sex"] == tw["sex"],
                    "rate_diff": abs(iv["heart_rate_bpm"] - ti["heart_rate_bpm"]),
                    "axis_diff": abs(float(axis_difference(ti["axis_deg"], clamp_axis(iv["axis_deg"])))),
                    "scores": {s["id"]: s["score"] for s in c["segments"]},
                    "notable": [s["id"] for s in c["segments"] if s["notable"]],
                    "reads_normal": reads_normal(data.served.get(you["ecg_id"]))})
    return out


def segment_report(res: list[dict], end_to_end: bool = False) -> dict:
    out = {}
    for g, (target, need) in GROUPS.items():
        rr = [r for r in res if r["found"] and g in groups_of(r["codes"]) and (g != "1AVB" or r["p_ok"])]
        hit = [r for r in rr if set(target) & set(r["notable"]) and not (end_to_end and r["reads_normal"])]
        alone = [r for r in rr if groups_of(r["codes"]) == [g]]
        top = [r for r in alone if r["notable"]
               and max((v, s) for s, v in r["scores"].items() if v is not None)[1] in target]
        other = [len(set(r["notable"]) - set(target)) / (len(C.SEGMENTS) - len(target)) for r in alone]
        out[g] = {**share(len(hit), len(rr)), "target": list(target), "needs": need,
                  "passes": bool(rr) and len(hit) / len(rr) >= need,
                  "target_has_top_score_alone": share(len(top), len(alone)),
                  "other_segments_highlighted_alone": round(float(np.mean(other)), 4) if other else None}
    return out


def validate(data: Data, lib: Library, library_readings: dict, fold: int = 10) -> dict:
    a = data.abnormal_rows(fold, diagnostic=True)
    res = run(data, lib, a)
    found = [r for r in res if r["found"]]
    why: dict[str, int] = {}
    for r in res:
        if not r["found"]:
            why[r["why"]] = why.get(r["why"], 0) + 1
    rd = {int(k): v for k, v in library_readings.items()}
    ok = lambda s, need: {**s, "needs": need, "passes": s["share"] is not None and s["share"] >= need}
    v2 = share(sum(bool(rd[r["twin"]].get("reads_normal")) for r in found), len(found))
    like = np.flatnonzero((data.fold >= 9) & data.label_ok & data.signal_ok & data.measured_ok)
    oos = [reads_normal(data.served.get(int(data.b["ecg_id"][r]))) for r in like]
    v3 = share(sum(r["rate_diff"] <= 10 and r["axis_diff"] <= 20 for r in found), len(found))
    nres = [r for r in run(data, lib, data.normal_rows(fold)) if r["found"]]
    v5 = share(sum(bool(r["notable"]) for r in nres), len(nres))
    rnd = run(data, lib, a, rng=np.random.default_rng(0))
    q = lambda v: {str(p): round(float(np.percentile(v, p)), 2) for p in (50, 90, 99)}
    return {
        "fold": fold, "population": int(len(a)), "library_size": len(lib),
        "V1_available": {**ok(share(len(found), len(a)), V1_MIN), "not_found": why},
        "V2_twin_reads_normal": {**ok(v2, V2_MIN), "different_twins": len({r["twin"] for r in found}), "in_sample": True,
                                 "out_of_sample_folds_9_10_library_rule": share(sum(oos), len(oos))},
        "V3_rate_and_axis": {**ok(v3, V3_MIN), "rate_diff_bpm": q([r["rate_diff"] for r in found]),
                             "axis_diff_deg": q([r["axis_diff"] for r in found]),
                             "tiers": {t[0]: sum(r["tier"] == t[0] for r in found) for t in TIERS},
                             "same_sex": share(sum(r["same_sex"] for r in found), len(found))},
        "V4_segment": segment_report(res),
        "V5_false_highlights": {**v5, "needs_at_most": V5_MAX, "passes": v5["share"] is not None and v5["share"] <= V5_MAX,
                                "by_segment": {s: sum(s in r["notable"] for r in nres) for s in C.SEGMENTS},
                                "end_to_end": share(sum(bool(r["notable"]) and not r["reads_normal"] for r in nres),
                                                    len(nres))},
        "reported": {"segment_end_to_end": segment_report(res, end_to_end=True),
                     "segment_sex_age_withheld": segment_report(run(data, lib, a, demographics=False)),
                     "segment_random_candidate": segment_report(rnd),
                     "distance": q([r["distance"] for r in found]),
                     "distance_random": q([r["distance"] for r in rnd if r["found"]])},
    }


# ------------------------------------------------------------------------------------------------ the files
def build(data: Data, out) -> dict:
    """Writes library.npz and card.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    k, b = np.flatnonzero(data.library_mask()), data.b
    f = out / LIBRARY_FILE
    np.savez_compressed(f, **{n: v[k] for n, v in b.items()})
    early = data.fold <= 8
    pct = lambda v, ps: {str(p): round(float(np.nanpercentile(v, p)), 1) for p in ps}
    card = {
        "name": "normal-twin", "version": VERSION, "created": time.strftime("%Y-%m-%d"),
        "what": "Another person's real ECG that cardiologists called normal: the nearest to yours at a similar heart rate "
                "and electrical axis. It is not a prediction of what your own heart would look like.",
        "source": PTBXL_CITE, "licence": "CC BY 4.0",
        "library": {"file": LIBRARY_FILE, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size,
                    "n": int(len(k)), "folds": "1-8", "label_rule": int((data.label_ok & early).sum()),
                    "label_and_signal_rules": int((data.label_ok & data.signal_ok & early).sum()),
                    "women": int((b["sex"][k] == 1).sum()), "men": int((b["sex"][k] == 0).sum()),
                    "age_percentiles": pct(b["age"][k], (5, 50, 95)),
                    "rate_percentiles": pct(b["intervals"][k, 0], (0, 1, 5, 50, 95, 99, 100))},
        "search": {"tiers": [dict(zip(("name", "rate_bpm", "axis_deg", "same_sex", "age_years", "fewest"), t)) for t in TIERS],
                   "embedding": "ECGFounder penultimate layer, PCA-128 int8 (results/evidence/map)"},
        "calibration": calibrate(data, data.library()),
        "preregistration": "ml/cardiosense_ml/twin/build.py docstring (19 Dec 2026)",
    }
    (out / CARD_FILE).write_text(json.dumps(card, indent=1), encoding="utf-8", newline="\n")
    return card


def finish(out, results: dict, library_readings: dict) -> dict:
    """Adds what the product must say to the built files: per library record whether our own model read it as normal
    (V2 failed: it often did not), and the fold-10 results. The beats, the calibration and the search do not change."""
    out = Path(out)
    f, c = out / LIBRARY_FILE, out / CARD_FILE
    card = json.loads(c.read_text(encoding="utf-8"))
    a = {k: v for k, v in np.load(f).items() if k != "reads_normal"}
    a["reads_normal"] = np.array([bool(library_readings[str(int(e))]["reads_normal"]) for e in a["ecg_id"]])
    np.savez_compressed(f, **a)
    card["library"].update(sha256=hashlib.sha256(f.read_bytes()).hexdigest(), bytes=f.stat().st_size,
                           model_reads_normal=int(a["reads_normal"].sum()))
    keep = ("k", "n", "share", "ci95", "needs", "needs_at_most", "passes")
    short = lambda v: {k: v[k] for k in keep if k in v}
    card["validation"] = {"fold": results["fold"], "people": results["V2_twin_reads_normal"]["n"],
                          **{k: short(results[k]) for k in results if k.startswith("V") and k != "V4_segment"},
                          "V4_segment": {g: short(v) for g, v in results["V4_segment"].items()},
                          "results_file": "ml/results/normal_twin.json"}
    c.write_text(json.dumps(card, indent=1), encoding="utf-8", newline="\n")
    return card


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("build", "check9", "validate", "finish"),
                    help="build: library and calibration; check9: the validation's code on fold 9 (a dry run); "
                         "validate: fold 10, written to results/normal_twin.json; "
                         "finish: that result and the model's reading of each record, into the card and the library")
    ap.add_argument("--extract", required=True, help="output of kaggle/job_twin_extract.py")
    ap.add_argument("--meta", required=True, help="folder with ptbxl_database.csv and scp_statements.csv")
    ap.add_argument("--readings", required=True, help="evidence job output (readings.npz, readings_meta.json)")
    ap.add_argument("--out", default=str(ML / "registry" / "normal-twin-v1"))
    a = ap.parse_args(argv)
    if a.step == "finish":
        res = json.loads((ML / "results" / "normal_twin.json").read_text(encoding="utf-8"))
        card = finish(a.out, res, json.loads((Path(a.extract) / "library_readings.json").read_text()))
        print(json.dumps({k: card[k] for k in ("library", "validation")}, indent=1))
        return
    data = Data(a.extract, a.meta, ML / "results" / "evidence" / "map", a.readings)
    if a.step == "build":
        card = build(data, a.out)
        print(json.dumps({k: card[k] for k in ("library", "calibration")}, indent=1))
        return
    lib = Library(a.out, data.map_ids, data.map_z)
    readings = json.loads((Path(a.extract) / "library_readings.json").read_text())
    rep = validate(data, lib, readings, fold=9 if a.step == "check9" else 10)
    print(json.dumps(rep, indent=1))
    if a.step == "validate":
        (ML / "results" / "normal_twin.json").write_text(json.dumps(results.stamp(rep), indent=1) + "\n",
                                                         encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
