"""Evidence data from what CardioSense serves: per-record readings of PTB-XL folds 9-10 and ECGFounder embeddings.

Runs on Kaggle (kaggle/job_evidence.py); the analysis (subgroups.py, failures.py, mapping.py) reads its outputs.

PRE-REGISTERED 17 Dec 2026, written before the job ran:

1. Readings (folds 9 and 10, every record with a PTB-XL label; fold 9 only for any choice, fold 10 for every reported
   number). Each record is read the way the API reads an upload of it: the 10-s 500 Hz PTB-XL signal (records500)
   as an ECG at 500 Hz -> diagnose.Registry over the five served bundles in the API's order (combined, light,
   partial, combined-wander, light-wander) -> the full reading (quality gate, routing, calls). Stored per record:
   the probabilities of the bundle that read it (kept even when the reading is refused, so refusing cannot flatter
   any number), the reading's status and calls, the quality verdict and problems, the bundle and the wander score.
   Also, cheap: the light bundle's probabilities (routed as served: light / light-wander) and the partial bundle's.
   Probabilities are computed once and reused for the reading (checked identical to an uncached reading on the
   first 20 records).
2. Embeddings: ECGFounder's penultimate layer (the 1024-value global average pool that feeds the final dense layer)
   of the served ecgfounder.onnx, exposed as an extra graph output of an otherwise unchanged copy, input built by
   serving.ecgfounder exactly as for an upload. Checked: the copy's logits equal the served model's on 20 records
   (max abs difference < 1e-5). For all 21,799 PTB-XL records.
3. Probes for the familiarity check (mapping.py), embedded the same way: damaged copies of every fold-10 record
   (white noise 0.3 mV SD, baseline wander 2 mV, one lead flat at zero; quality_calibrate.damage, rng seed = ecg_id)
   and up to 500 random records per external hospital (Georgia, CPSC 2018, Chapman-Shaoxing, Ningbo; numpy
   default_rng(0) per dataset, sorted file list), read by io.readers like an upload; records ECGFounder cannot read
   (under 10 s, missing leads) are counted and skipped.
4. The map, neighbours and familiarity are then built by mapping.build with the rules in its docstring.

Nothing here is tuned on fold 10 or on the external records.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SERVED_ORDER = ("ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1", "ptbxl71-combined-wander-v1",
                "ptbxl71-light-wander-v1")
DAMAGE = (("white_noise_mV", 0.3), ("wander_mV", 2.0), ("leads_off", 1))
EXTERNAL_PER_DATASET = 500
CALL_CODE = {"likely": 1, "unlikely": 0, "can't tell": -1, None: -2}
_W: dict = {}


# ------------------------------------------------------------------------------------------------ the embedding model
def embedding_graph(src: str | Path):
    """(model, output name): the served ECGFounder ONNX with the input of its final dense layer as an extra output.
    Weights and every other node are unchanged."""
    import onnx

    m = onnx.load(str(src))
    dense = [n for n in m.graph.node if n.op_type == "Gemm" and any(i.endswith("dense.weight") for i in n.input)]
    if len(dense) != 1:
        raise RuntimeError(f"expected one final dense layer, found {len(dense)}")
    name = dense[0].input[0]
    if name not in [o.name for o in m.graph.output]:
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return m, name


def embedding_model(src: str | Path, dst: str | Path) -> str:
    """Copy of the served ECGFounder ONNX with the embedding as an extra output (embedding_graph), saved to dst.
    Returns the name of that output."""
    import onnx

    m, name = embedding_graph(src)
    onnx.save(m, str(dst))
    return name


def _embed(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(embedding [1024], logits [71]) from the embedding model for one serving.ecgfounder input [5000, 12]."""
    s = _W["embed"]
    outs = s.run(None, {s.get_inputs()[0].name: x.T[None].astype(np.float32)})
    names = [o.name for o in s.get_outputs()]
    return np.asarray(outs[names.index(_W["embed_name"])]).reshape(-1), np.asarray(outs[names.index("logits")])[0]


# ------------------------------------------------------------------------------------------------ workers
def _init(bundle_dirs: dict | None, embed_path: str | None, embed_name: str | None):
    from ..ort_session import ort_session

    if bundle_dirs:
        from ..diagnose import Diagnoser, Registry

        d = {k: Diagnoser(v) for k, v in bundle_dirs.items()}
        _W["reg"] = Registry([d[k] for k in SERVED_ORDER])
        _W["light"] = Registry([d["ptbxl71-light-v1"], d["ptbxl71-light-wander-v1"]])
        _W["partial"] = d["ptbxl71-partial-v1"]
    if embed_path:
        _W["embed"] = ort_session(embed_path, threads=1)
        _W["embed_name"] = embed_name


def ptbxl_ecg(path: str | Path, signal: np.ndarray | None = None):
    from ..data.wfdb_lite import read_record
    from ..io.ecg import ECG

    x = read_record(path)[0][:5000] if signal is None else signal
    return ECG(signal=np.asarray(x, np.float32), fs=500.0, source="ptbxl")


def read_served(reg, ecg, cache: bool = True) -> dict:
    """The served reading of one ECG plus the probabilities of the bundle that read it (even if it refused)."""
    from ..io.ecg import ECGInputError

    m, routed = reg.choose(ecg)
    try:
        p, notes = m.probabilities(ecg)
    except ECGInputError:
        p, notes = None, []
    if cache and p is not None:
        m.probabilities = lambda _e, _r=(p, notes): _r  # the reading reuses them (instance attribute)
    try:
        r = m(ecg, routed=routed)
    finally:
        if cache and p is not None:
            del m.probabilities
    calls = {s["code"]: s["call"] for s in r.get("statements", [])}
    flagged = {s["code"]: s["flagged"] for s in r.get("statements", [])}
    codes = [s["code"] for s in m.bundle["statements"]]
    q = r.get("quality") or {}
    return {"bundle": m.bundle["name"], "status": r["status"], "reason": r.get("reason"),
            "p": None if p is None else np.asarray(p, np.float32),
            "calls": np.array([CALL_CODE[calls.get(c)] for c in codes], np.int8),
            "flagged": np.array([int(flagged[c]) if c in flagged else -1 for c in codes], np.int8),
            "verdict": q.get("verdict"), "problems": q.get("problems") or {},
            "routed_mV": None if not routed else float(routed["value"])}


def _served_one(args) -> dict:
    ecg_id, path = args
    from .. import serving

    try:
        ecg = ptbxl_ecg(path)
        out = {"ecg_id": ecg_id, **read_served(_W["reg"], ecg)}
        lm, _ = _W["light"].choose(ecg)
        out["light_bundle"] = lm.bundle["name"]
        out["p_light"] = lm.probabilities(ecg)[0].astype(np.float32)
        out["p_partial"] = _W["partial"].probabilities(ecg)[0].astype(np.float32)
        out["wander_mV"] = float(serving.wander_mV(ecg))
        return out
    except Exception as e:  # counted, never silently dropped
        return {"ecg_id": ecg_id, "error": f"{type(e).__name__}: {e}"[:200]}


def _embed_one(args) -> dict:
    """args: (key, kind, path, extra). kind: ptbxl | damage | external."""
    key, kind, path, extra = args
    from .. import serving
    from ..io.ecg import ECGInputError

    try:
        if kind == "external":
            from ..io.readers import read_ecg

            hea = Path(path)
            files = {hea.name: hea.read_bytes()}
            for ext in (".mat", ".dat"):
                f = hea.with_suffix(ext)
                if f.exists():
                    files[f.name] = f.read_bytes()
            ecg = read_ecg(files)
        else:
            ecg = ptbxl_ecg(path)
            if kind == "damage":
                from ..quality_calibrate import damage

                dkind, level, seed = extra
                y = damage(ecg.signal.astype(np.float64), dkind, level, np.random.default_rng(seed))
                ecg = ptbxl_ecg(path, y)
        x = serving.ecgfounder(ecg)[0]
    except ECGInputError as e:
        return {"key": key, "skip": str(e)[:120]}
    except Exception as e:
        return {"key": key, "error": f"{type(e).__name__}: {e}"[:200]}
    emb, z = _embed(x)
    return {"key": key, "emb": emb.astype(np.float32), "logits": z.astype(np.float32)}


# ------------------------------------------------------------------------------------------------ run
def _stack(rows: list[dict], key: str, dim: int) -> np.ndarray:
    return np.stack([r[key] if r.get(key) is not None else np.full(dim, np.nan, np.float32) for r in rows])


def save_readings(rows: list[dict], codes: list[str], out: Path) -> dict:
    import json

    ok = [r for r in rows if "error" not in r]
    k = len(codes)
    np.savez_compressed(out / "readings.npz", ecg_id=np.array([r["ecg_id"] for r in ok]),
                        p=_stack(ok, "p", k), p_light=_stack(ok, "p_light", k), p_partial=_stack(ok, "p_partial", k),
                        calls=np.stack([r["calls"] for r in ok]), flagged=np.stack([r["flagged"] for r in ok]),
                        wander_mV=np.array([r["wander_mV"] for r in ok]), codes=np.array(codes))
    side = [{k2: r[k2] for k2 in ("ecg_id", "bundle", "light_bundle", "status", "reason", "verdict", "problems",
                                  "routed_mV")} for r in ok]
    (out / "readings_meta.json").write_text(json.dumps(side))
    errors = [r for r in rows if "error" in r]
    return {"n": len(ok), "errors": len(errors), "error_examples": errors[:5]}


def external_files(datasets: dict, per_dataset: int = EXTERNAL_PER_DATASET) -> dict[str, list[str]]:
    out = {}
    for name, root in datasets.items():
        heas = sorted(Path(root).rglob("*.hea"))
        if per_dataset and len(heas) > per_dataset:
            rng = np.random.default_rng(0)
            heas = [heas[i] for i in sorted(rng.choice(len(heas), per_dataset, replace=False))]
        out[name] = [str(h) for h in heas]
    return out


def run(ptbxl_root: str | Path, bundle_dirs: dict, external: dict, out: str | Path, workers: int = 4,
        limit: int | None = None) -> dict:
    """Passes 1-3 of the module docstring. Writes readings.npz/readings_meta.json, embeddings.npz, probes.npz."""
    import json

    from . import labels as L

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta, scp = L.load_meta(ptbxl_root)
    root = Path(ptbxl_root)
    if not (root / "ptbxl_database.csv").exists():
        root = sorted(root.rglob("ptbxl_database.csv"))[0].parent
    with open(Path(bundle_dirs["ptbxl71-combined-v1"]) / "bundle.json") as f:
        codes = [s["code"] for s in json.load(f)["statements"]]
    has_label = meta["scp_codes"].apply(lambda sc: any(c in codes for c in sc))
    meta = meta[has_label]
    if limit:
        meta = meta.groupby("strat_fold", group_keys=False).head(limit)
    report: dict = {"n_records": int(len(meta)), "codes": codes}

    embed_path = str(out / "ecgfounder_embed.onnx")
    embed_name = embedding_model(Path(bundle_dirs["ptbxl71-combined-v1"]) / "ecgfounder.onnx", embed_path)
    report["embedding_output"] = embed_name

    # 1. readings
    jobs = [(int(i), str(root / meta.loc[i, "filename_hr"])) for i in meta.index if meta.loc[i, "strat_fold"] >= 9]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(bundle_dirs, None, None)) as pool:
        rows = list(pool.map(_served_one, jobs, chunksize=4))
    report["readings"] = save_readings(rows, codes, out)
    report["readings"]["seconds"] = round(time.time() - t0)
    print("readings:", report["readings"], flush=True)

    # 2-3. embeddings and probes
    ejobs = [(f"ptbxl:{i}", "ptbxl", str(root / meta.loc[i, "filename_hr"]), None) for i in meta.index]
    f10 = [i for i in meta.index if meta.loc[i, "strat_fold"] == 10]
    for dkind, level in DAMAGE:
        ejobs += [(f"damage:{dkind}:{i}", "damage", str(root / meta.loc[i, "filename_hr"]), (dkind, level, int(i)))
                  for i in f10]
    ext = external_files(external, EXTERNAL_PER_DATASET if not limit else limit)
    for name, files in ext.items():
        ejobs += [(f"external_{name}:{Path(h).stem}", "external", h, None) for h in files]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(None, embed_path, embed_name)) as pool:
        res = list(pool.map(_embed_one, ejobs, chunksize=8))
    got = {r["key"]: r for r in res}
    ids = [i for i in meta.index if "emb" in got.get(f"ptbxl:{i}", {})]
    np.savez_compressed(out / "embeddings.npz", ecg_id=np.array(ids, np.int64),
                        fold=meta.loc[ids, "strat_fold"].to_numpy(np.int8),
                        emb=np.stack([got[f"ptbxl:{i}"]["emb"] for i in ids]),
                        logits=np.stack([got[f"ptbxl:{i}"]["logits"] for i in ids]).astype(np.float16))
    probes, counts = {}, {}
    for r in res:
        group, _, rest = r["key"].partition(":")
        if group == "ptbxl":
            continue
        name = group if group.startswith("external_") else "damaged_" + rest.split(":")[0]
        c = counts.setdefault(name, {"embedded": 0, "skipped": 0, "errors": 0, "skip_reasons": {}})
        if "emb" in r:
            probes.setdefault(name, []).append(r["emb"])
            c["embedded"] += 1
        elif "skip" in r:
            c["skipped"] += 1
            c["skip_reasons"][r["skip"]] = c["skip_reasons"].get(r["skip"], 0) + 1
        else:
            c["errors"] += 1
    np.savez_compressed(out / "probes.npz", **{k: np.stack(v) for k, v in probes.items()})
    report["embeddings"] = {"n": len(ids), "missing": int(len(meta) - len(ids)),
                            "errors": [r for r in res if "error" in r][:5]}
    report["probes"] = counts
    report["seconds"] = round(time.time() - t0)
    (out / "extract_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report
