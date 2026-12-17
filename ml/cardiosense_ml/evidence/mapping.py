"""The model's map (feature 21, B3.4): PCA-128 int8 embeddings, a 3D UMAP layout, neighbours and familiarity.

PRE-REGISTERED 17 Dec 2026, before any embedding existed (the job that makes them is kaggle/job_evidence.py):

* Embedding: ECGFounder's penultimate layer (global average pool, 1024 values, the input of the final dense layer) of
  the served combined bundle's ecgfounder.onnx, input built by serving.ecgfounder exactly as for an upload.
* PCA: fit on folds 1-9 (centred, no scaling), 128 components. int8 per dimension: offset = (max + min) / 2,
  scale = (max - min) / 254 over folds 1-9; q = clip(round((z - offset) / scale), -127, 127). Every distance below is
  Euclidean between DEQUANTISED int8 vectors (z = q * scale + offset), i.e. exactly what the browser holds.
* Layout: UMAP to 3D (n_neighbors 15, min_dist 0.1, Euclidean, random_state 0) fit on folds 1-9; fold 10 (and any new
  ECG) is placed at the distance-weighted mean (w = 1 / (d + 1e-6)) of the positions of its k = 15 nearest folds 1-9
  points. Coordinates are centred and scaled into [-1, 1].
* Neighbours shown for an ECG: its k = 15 nearest folds 1-9 points (the five nearest glow).
* Familiarity: mean distance to the k = 15 nearest points of the REFERENCE set = folds 1-8 (the model's training
  records; folds 9 and 10 are patient-disjoint from them, so no record finds its own patient). Turned into a
  percentile against fold 9 (101 quantiles stored). "Unfamiliar" = above fold 9's 99th percentile (95th reported too).
* Its power: AUC (score, higher = less familiar) of each probe set against clean fold 10, with a 95% bootstrap CI
  (1000 resamples of both sets, seed 0): external hospitals (Georgia, CPSC 2018, Chapman-Shaoxing, Ningbo; 500
  random 10-s 12-lead records each), and damaged copies of every fold-10 record (white noise 0.3 mV SD, baseline
  wander 2 mV, one lead flat at zero; quality_calibrate.damage, seed = ecg_id). Also the share flagged unfamiliar.
* Neighbour agreement on fold 10 (k = 15 from folds 1-9): (a) the neighbours' most common dominant superclass equals
  the record's (records with a diagnostic superclass), against the majority-class rate and a label-shuffled baseline
  (seed 0); (b) the share of the 5 nearest whose labels contain the record's dominant statement; (c) per statement
  with >= 10 fold-10 positives, AUC of "share of the 15 neighbours carrying it", macro-averaged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import stats

DIMS = 128
K = 15
GLOW = 5
UMAP_PARAMS = {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean", "random_state": 0}
UNFAMILIAR_PCT = 99
EPS = 1e-6
N_BOOT = 1000


# ------------------------------------------------------------------------------------------------ PCA and int8
def fit_pca(e: np.ndarray, dims: int = DIMS) -> dict:
    e = np.asarray(e, np.float64)
    mean = e.mean(axis=0)
    _, s, vt = np.linalg.svd(e - mean, full_matrices=False)
    var = s ** 2
    return {"mean": mean.astype(np.float32), "components": vt[:dims].astype(np.float32),
            "explained": float(var[:dims].sum() / var.sum())}


def project(e: np.ndarray, pca: dict) -> np.ndarray:
    return ((np.asarray(e, np.float32) - pca["mean"]) @ pca["components"].T).astype(np.float32)


def fit_int8(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = z.min(axis=0), z.max(axis=0)
    scale = np.maximum((hi - lo) / 254.0, 1e-12).astype(np.float32)
    return scale, ((hi + lo) / 2).astype(np.float32)


def quantise(z: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return np.clip(np.round((z - offset) / scale), -127, 127).astype(np.int8)


def dequantise(q: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * scale + offset).astype(np.float32)


# ------------------------------------------------------------------------------------------------ neighbours
def knn(query: np.ndarray, ref: np.ndarray, k: int = K, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean k nearest neighbours: (distances, indices into ref), nearest first."""
    query = np.asarray(query, np.float32)
    ref = np.asarray(ref, np.float32)
    rr = (ref.astype(np.float64) ** 2).sum(axis=1)
    k = min(k, len(ref))
    dist = np.empty((len(query), k), np.float32)
    idx = np.empty((len(query), k), np.int64)
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk].astype(np.float64)
        d2 = (q ** 2).sum(axis=1)[:, None] + rr[None] - 2 * q @ ref.T.astype(np.float64)
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dd = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(dd, axis=1)
        idx[s:s + chunk] = np.take_along_axis(part, order, axis=1)
        dist[s:s + chunk] = np.sqrt(np.maximum(np.take_along_axis(dd, order, axis=1), 0))
    return dist, idx


def place(dist: np.ndarray, idx: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Distance-weighted mean of the neighbours' positions (the website's rule for a new ECG)."""
    w = 1.0 / (np.asarray(dist, np.float64) + EPS)
    w = w / w.sum(axis=1, keepdims=True)
    return (w[:, :, None] * coords[idx]).sum(axis=1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ familiarity
def familiarity_score(z: np.ndarray, ref: np.ndarray, k: int = K) -> np.ndarray:
    return knn(z, ref, k)[0].mean(axis=1)


def percentile(score: np.ndarray, calib_quantiles: np.ndarray) -> np.ndarray:
    """Percentile (0-100) of scores against the stored 101 calibration quantiles (linear between them)."""
    return np.interp(score, calib_quantiles, np.linspace(0, 100, len(calib_quantiles)))


def familiarity_power(probe: np.ndarray, clean: np.ndarray, thresholds: dict, n_boot: int = N_BOOT,
                      seed: int = 0) -> dict:
    """AUC (probe vs clean; higher score = less familiar) with a bootstrap CI, and the share above each threshold."""
    probe, clean = np.asarray(probe, float), np.asarray(clean, float)
    y = np.r_[np.ones(len(probe)), np.zeros(len(clean))]
    s = np.r_[probe, clean]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        a = probe[rng.integers(0, len(probe), len(probe))]
        b = clean[rng.integers(0, len(clean), len(clean))]
        boots.append(stats.auc(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if n_boot else (np.nan, np.nan)
    return {"n_probe": len(probe), "n_clean": len(clean), "auc": stats.r4(stats.auc(y, s)),
            "auc_ci95": [stats.r4(lo), stats.r4(hi)],
            "flagged_share": {name: {"probe": stats.r4((probe > t).mean()), "clean": stats.r4((clean > t).mean())}
                              for name, t in thresholds.items()}}


# ------------------------------------------------------------------------------------------------ agreement
def neighbour_agreement(idx_f10: np.ndarray, y_ref: np.ndarray, y_f10: np.ndarray, dom_f10: np.ndarray,
                        sup_ref: np.ndarray, sup_f10: np.ndarray, codes: list[str], seed: int = 0) -> dict:
    """Pre-registered agreement measures (module docstring), each with its n."""
    out = {"k": int(idx_f10.shape[1]), "glow": GLOW}

    def superclass_agree(sup_lab: np.ndarray) -> tuple[float, int]:
        has = sup_f10 >= 0
        votes = sup_lab[idx_f10[has]]
        maj = np.array([np.bincount(v[v >= 0], minlength=8).argmax() if (v >= 0).any() else -1 for v in votes])
        return float((maj == sup_f10[has]).mean()), int(has.sum())

    acc, n = superclass_agree(sup_ref)
    shuffled = np.random.default_rng(seed).permutation(sup_ref)
    acc_shuf, _ = superclass_agree(shuffled)
    has = sup_f10 >= 0
    majority = float(np.bincount(sup_f10[has]).max() / has.sum()) if has.any() else None
    out["superclass_top1"] = {"n": n, "agreement": stats.r4(acc), "majority_class_rate": stats.r4(majority),
                              "shuffled_labels": stats.r4(acc_shuf)}

    hasd = dom_f10 >= 0
    near = idx_f10[hasd, :GLOW]
    share = y_ref[near, dom_f10[hasd][:, None]].mean(axis=1)
    out["dominant_in_nearest5"] = {"n": int(hasd.sum()), "mean_share": stats.r4(share.mean()),
                                   "any_of_5": stats.r4((share > 0).mean())}

    score = y_ref[idx_f10].mean(axis=1)  # [n, statements]: share of the 15 carrying each statement
    a = stats.auc_columns(y_f10, score)
    pos = y_f10.sum(axis=0)
    keep = (pos >= stats.TOO_FEW) & np.isfinite(a)
    out["knn_label_auc"] = {"statements": int(keep.sum()), "min_positives": stats.TOO_FEW,
                            "macro_auc": stats.r4(np.mean(a[keep])) if keep.any() else None,
                            "per_statement": {codes[j]: {"auc": stats.r4(a[j]), "positives": int(pos[j]),
                                                         "n": int(len(y_f10))}
                                              for j in np.flatnonzero(keep)}}
    return out


# ------------------------------------------------------------------------------------------------ build
def _umap(x: np.ndarray) -> tuple[np.ndarray, str]:
    import umap

    return umap.UMAP(**UMAP_PARAMS).fit_transform(x).astype(np.float32), f"umap-learn {umap.__version__}"


def _bits(y: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(y, np.uint8), axis=1, bitorder="little")


def _write(out: Path, name: str, arr: np.ndarray, files: dict, about: str) -> None:
    arr = np.ascontiguousarray(arr)
    data = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
    (out / name).write_bytes(data)
    files[name] = {"dtype": arr.dtype.str.lstrip("<|"), "shape": list(arr.shape), "bytes": len(data),
                   "sha256": hashlib.sha256(data).hexdigest(), "about": about}


def build(emb: np.ndarray, rec: dict, codes: list[str], names: dict, out: str | Path,
          probes: dict[str, np.ndarray] | None = None, reducer=None) -> dict:
    """Map assets and their meta.json from embeddings aligned with rec (labels.record_table order).

    probes: {name: [m, 1024] embeddings} of external / damaged records, for the familiarity check.
    reducer: x -> (coords [n, 3], description); UMAP by default (tests pass a cheap one)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fold = np.asarray(rec["fold"])
    lay = fold <= 9          # the layout's own points
    refm = fold <= 8         # the familiarity reference
    f9, f10 = fold == 9, fold == 10
    pca = fit_pca(emb[lay], DIMS)
    z = project(emb, pca)
    scale, offset = fit_int8(z[lay])
    q = quantise(z, scale, offset)
    zq = dequantise(q, scale, offset)

    coords_lay, how = (reducer or _umap)(zq[lay])
    centre = (coords_lay.max(axis=0) + coords_lay.min(axis=0)) / 2
    span = float(np.abs(coords_lay - centre).max()) or 1.0
    coords = np.zeros((len(emb), 3), np.float32)
    coords[lay] = (coords_lay - centre) / span
    lay_idx = np.flatnonzero(lay)
    d10, i10 = knn(zq[f10], zq[lay], K)
    coords[f10] = place(d10, i10, coords[lay])

    # how well the placement rule reproduces the layout itself: folds 1-9 points placed by their other neighbours
    rng = np.random.default_rng(0)
    probe_idx = rng.choice(lay_idx, size=min(2000, len(lay_idx)), replace=False)
    dp, ip = knn(zq[probe_idx], zq[lay], K + 1)
    dp, ip = dp[:, 1:], ip[:, 1:]  # drop the point itself
    moved = np.linalg.norm(place(dp, ip, coords[lay]) - coords[probe_idx], axis=1)
    nn_gap = np.linalg.norm(coords[lay][ip[:, 0]] - coords[probe_idx], axis=1)

    ref = zq[refm]
    s9 = familiarity_score(zq[f9], ref)
    s10 = familiarity_score(zq[f10], ref)
    calib = np.percentile(s9, np.arange(101)).astype(np.float32)
    thr = {"p95": float(calib[95]), "p99": float(calib[UNFAMILIAR_PCT])}
    power = {}
    for name, pe in (probes or {}).items():
        if len(pe):
            zp = dequantise(quantise(project(pe, pca), scale, offset), scale, offset)
            power[name] = familiarity_power(familiarity_score(zp, ref), s10, thr)
    pooled_ext = [k for k in power if k.startswith("external_")]
    if len(pooled_ext) > 1:
        zs = np.concatenate([dequantise(quantise(project(probes[k], pca), scale, offset), scale, offset)
                             for k in pooled_ext])
        power["external_all"] = familiarity_power(familiarity_score(zs, ref), s10, thr)

    agree = neighbour_agreement(i10, rec["y"][lay], rec["y"][f10], rec["dominant"][f10], rec["superclass"][lay],
                                rec["superclass"][f10], codes)

    files: dict = {}
    _write(out, "embeddings_int8.bin", q, files, "PCA-128 of ECGFounder embeddings, int8; z = q * scale + offset")
    _write(out, "coords_f32.bin", coords, files, "3D position in [-1, 1]; fold 10 placed by its 15 neighbours")
    _write(out, "ecg_id_i32.bin", np.asarray(rec["ecg_id"], np.int32), files, "PTB-XL ecg_id")
    _write(out, "fold_u8.bin", fold.astype(np.uint8), files, "PTB-XL strat_fold (1-8 train, 9 calibration, 10 test)")
    _write(out, "dominant_u8.bin", np.where(rec["dominant"] < 0, 255, rec["dominant"]).astype(np.uint8), files,
           "index into statements of the dominant statement; 255 none")
    _write(out, "superclass_u8.bin", np.where(rec["superclass"] < 0, 255, rec["superclass"]).astype(np.uint8),
           files, "index into superclasses; 255 none (no diagnostic statement)")
    _write(out, "labels_bits_u8.bin", _bits(rec["y"]), files,
           "all statements per record, packed bits (little bit order): bit j of the row = statement j")
    age = np.asarray(rec["age"], float)
    _write(out, "age_u8.bin", np.where(np.isfinite(age), np.clip(age, 0, 90), 255).astype(np.uint8), files,
           "age in years, 90 = 90 or older (PTB-XL hides ages above 89), 255 unknown")
    sex = np.array([{"male": 0, "female": 1}.get(s, 255) for s in rec["sex"]], np.uint8)
    _write(out, "sex_u8.bin", sex, files, "0 male, 1 female, 255 unknown")
    np.savez_compressed(out / "projection.npz", mean=pca["mean"], components=pca["components"], scale=scale,
                        offset=offset)
    files["projection.npz"] = {"bytes": (out / "projection.npz").stat().st_size, "for": "server",
                               "about": "1024 -> 128 projection, int8 scale and offset, for embedding a new ECG"}
    from . import labels as L

    meta = {
        "version": 1, "n": int(len(emb)), "dims": DIMS, "k": K, "glow": GLOW,
        "statements": [{"code": c, "name": names.get(c, c)} for c in codes],
        "superclasses": list(L.SUPERCLASSES),
        "embedding": {"model": "ptbxl71-combined ECGFounder (served ONNX), penultimate layer", "dims_raw": int(
            emb.shape[1]), "pca_fit": "folds 1-9", "pca_explained_variance": stats.r4(pca["explained"])},
        "quantisation": {"rule": "q = clip(round((z - offset) / scale), -127, 127); z = q * scale + offset",
                         "scale": [float(v) for v in scale], "offset": [float(v) for v in offset]},
        "layout": {"method": how, "params": UMAP_PARAMS, "fit": "folds 1-9",
                   "placement": "distance-weighted mean (w = 1 / (d + 1e-6)) of the k nearest folds 1-9 points",
                   "placement_check": {"n": int(len(probe_idx)), "median_shift": stats.r4(np.median(moved)),
                                       "median_nearest_gap": stats.r4(np.median(nn_gap)),
                                       "about": "folds 1-9 points placed from their 15 other neighbours vs their "
                                                "own UMAP position (map units; the map spans [-1, 1])"}},
        "neighbours": {"search": "exact Euclidean on dequantised int8 vectors", "among": "folds 1-9", "k": K},
        "familiarity": {
            "score": "mean distance to the 15 nearest folds 1-8 points (dequantised int8 space)",
            "reference": "folds 1-8", "calibration": "fold 9", "n_calibration": int(f9.sum()),
            "quantiles": [float(v) for v in calib], "unfamiliar_above_percentile": UNFAMILIAR_PCT,
            "thresholds": thr, "fold10": {"n": int(f10.sum()), "median_percentile": stats.r4(np.median(
                percentile(s10, calib)))},
            "power": power},
        "agreement_fold10": agree,
        "files": files,
        "total_bytes": int(sum(f["bytes"] for f in files.values())),
        "preregistration": "ml/cardiosense_ml/evidence/mapping.py docstring (17 Dec 2026)",
        "license": "PTB-XL (CC BY 4.0): Wagner et al., Scientific Data 2020; labels shown with credit",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
