"""Digitisation benchmark on PhysioNet ECG-Image-Database: sample images, run a digitiser, score, save.

Runs inside the Kaggle jobs `ml/kaggle/job_digit_*.py` (CPU only). For every image it stores the digitised signal in
standard form (`digitisers.py`) and one metrics line (`metrics.score`), so `report.py` can rebuild every number and the
lead session can run classifiers on exactly these signals.

Outputs under `out/`:
- `signals/<tool>_s<seed>_<group>_<chunk>.npz`: one float32 [n, 12] mV array per scored item, key = item key
  (D0/D1: `D0_000022_06`; D2: `D2_000001_01`, both pages merged). NaN = not recovered.
- `metrics.jsonl`: one JSON line per scored item (tool, seed, source, record, variant, status, per-lead metrics).
- `pages.jsonl` (D2): one line per page image with its own status.
- `run.json`: tool versions, sample definition, timings.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from ..data.wfdb_lite import read_record
from ..io.ecg import LEADS, canonical_lead
from . import digitisers as dg
from . import metrics as mt

SAMPLE_SEED = 2026
IMAGE_EXT = (".png", ".jpg", ".jpeg")
D0_VARIANTS = ("02", "04", "05", "06", "07", "10", "11", "12", "13", "15")  # 01 and 14 are PDFs
D1_VARIANTS = ("04", "05", "06", "07")                                      # 01 is a PDF
D2_VARIANTS = ("00", "01", "02")


def database_root() -> str:
    hits = glob.glob("/kaggle/input/**/D0", recursive=True)
    if not hits:
        raise FileNotFoundError("ECG-Image-Database not attached (no D0 folder under /kaggle/input)")
    return os.path.dirname(hits[0])


def list_records(base: str, source: str) -> list[str]:
    return sorted(os.path.basename(p) for p in glob.glob(f"{base}/{source}/{source}_*") if os.path.isdir(p))


def sample_records(base: str, source: str, n: int | None, seed: int = SAMPLE_SEED) -> list[str]:
    """Deterministic sample (sorted IDs, numpy default_rng(seed) choice); n=None or n >= all -> all records."""
    recs = list_records(base, source)
    if n is None or n >= len(recs):
        return recs
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(recs, size=n, replace=False).tolist())


def image_path(base: str, source: str, record: str, suffix: str) -> str | None:
    for p in glob.glob(f"{base}/{source}/{record}/{record}_{suffix}.*"):
        if p.lower().endswith(IMAGE_EXT):
            return p
    return None


def load_truth(base: str, source: str, record: str) -> tuple[np.ndarray, float]:
    """True signal, [n, 12] float32 mV in LEADS order, and its sampling rate."""
    sig, hdr = read_record(f"{base}/{source}/{record}/{record}")
    out = np.full((sig.shape[0], 12), np.nan, np.float32)
    seen = set()
    for j, name in enumerate(hdr.leads):
        lead = canonical_lead(name)
        if lead is None or lead in seen:
            raise ValueError(f"{record}: unexpected lead name {name!r}")
        seen.add(lead)
        out[:, LEADS.index(lead)] = sig[:, j]
    if len(seen) != 12:
        raise ValueError(f"{record}: {len(seen)} leads")
    return out, float(hdr.fs)


def plan_items(base: str, source: str, records: list[str], variants: tuple[str, ...]) -> list[dict]:
    """Items to score. D0/D1: one image each. D2: one ECG = limb page + chest page of the same variant."""
    items = []
    for rec in records:
        for v in variants:
            if source == "D2":
                pages = {pg: image_path(base, source, rec, f"{pg}{v}") for pg in "lp"}
                items.append({"key": f"{rec}_{v}", "source": source, "record": rec, "variant": v, "pages": pages})
            else:
                items.append({"key": f"{rec}_{v}", "source": source, "record": rec, "variant": v,
                              "pages": {"": image_path(base, source, rec, v)}})
    return items


def _page_name(item: dict, page: str) -> str:
    # Open-ECG-Digitizer picks the 6x1 layout family from the file name ("limb" / "precordial")
    if item["source"] == "D2":
        return f"{item['record']}_{'limb' if page == 'l' else 'precordial'}_{item['variant']}"
    return item["key"]


def _append(path: Path, rows: list[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def _done_keys(path: Path, tool: str, seed: int) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for ln in path.read_text().splitlines():
        r = json.loads(ln)
        if r["tool"] == tool and r["seed"] == seed:
            out.add(r["key"])
    return out


def _score_item(args) -> tuple[dict | None, list[dict], np.ndarray | None]:
    """Read one item's tool output, put it in standard form, score it. Runs in a worker process."""
    from . import tools

    base, tool_name, seed, it, tmp, crashed, secs_per_image = args
    true, fs = load_truth(base, it["source"], it["record"])
    src = dg.SOURCES[it["source"]]
    per_page, page_status, pages = {}, {}, []
    for pg, p in it["pages"].items():
        name = _page_name(it, pg)
        if not p:
            per_page[pg], page_status[pg] = None, "image_missing"
            continue
        if tool_name == "open-ecg-digitizer":
            raw = tools.read_ahus_csv(Path(tmp) / f"{name}_timeseries_canonical.csv")
            on_page = None
            if it["source"] == "D2":
                on_page = dg.CABRERA_LIMB_PAGE if pg == "l" else dg.CHEST_LEADS
            x = dg.from_open_ecg(raw, true.shape[0], on_page)
            status = "ok" if x is not None else ("tool_crash" if crashed else "no_output")
        else:
            npz, err = Path(tmp) / f"{name}.npz", Path(tmp) / f"{name}.error.txt"
            x = None
            if npz.exists():
                z = np.load(npz)
                x = dg.from_oxford({k: z[k] for k in z.files if k != "_meta"}, true.shape[0], fs)
                status = "ok" if x is not None else "no_output"
            else:
                status = "no_output" if err.exists() else "not_run"  # not_run: stopped by the time budget
        per_page[pg], page_status[pg] = x, status
        if it["source"] == "D2":
            pages.append({"tool": tool_name, "seed": seed, "key": it["key"], "page": pg, "status": status})
    statuses = set(page_status.values())
    if statuses & {"not_run", "tool_crash"}:
        return None, [], None  # not a result: the item is left for a later run
    est = dg.combine_pages(per_page) if it["source"] == "D2" else per_page[""]
    mask = dg.printed_mask(src["layout"], true.shape[0], fs)
    m = mt.score(true, est, mask, fs, LEADS)
    status = "ok" if est is not None else ("image_missing" if statuses == {"image_missing"} else "no_output")
    row = {"tool": tool_name, "seed": seed, "key": it["key"], "source": it["source"], "record": it["record"],
           "variant": it["variant"], "status": status, "page_status": page_status,
           "chunk_seconds_per_image": secs_per_image, **m}
    return row, pages, (est.astype(np.float32) if est is not None else None)


def run(base: str, tool_name: str, items: list[dict], seeds: tuple[int, ...], out: str | Path, group: str,
        chunk: int = 40, budget_s: float = 3 * 3600, workers: int = 4, oxford_tta: bool = True,
        t_start: float | None = None) -> dict:
    """Digitise, score and save `items` with one tool, for each seed. Stops cleanly when the time budget is spent.

    Items already in metrics.jsonl for (tool, seed) are skipped, so a job can be rerun to finish a sample.
    """
    import multiprocessing
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    from . import tools

    out = Path(out)
    (out / "signals").mkdir(parents=True, exist_ok=True)
    t_start = t_start or time.time()
    spec = tools.AHUS if tool_name == "open-ecg-digitizer" else tools.OXFORD
    tool = tools.setup(spec)
    log = {"tool": tool.info, "group": group, "seeds": list(seeds), "n_items": len(items), "chunks": []}
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for seed in seeds:
            done = _done_keys(out / "metrics.jsonl", tool_name, seed)
            todo = [it for it in items if it["key"] not in done]
            for c0 in range(0, len(todo), chunk):
                if time.time() - t_start > budget_s:
                    log["stopped_by_budget"] = True
                    print(f"time budget reached: {tool_name} seed {seed}, {c0} of {len(todo)} items", flush=True)
                    break
                part = todo[c0: c0 + chunk]
                images = {_page_name(it, pg): p for it in part for pg, p in it["pages"].items() if p}
                tmp = Path(f"/tmp/run_{tool_name}_{seed}_{group}_{c0}")
                t0 = time.time()
                if not images:
                    res = {"returncode": None, "log_tail": ""}
                elif tool_name == "open-ecg-digitizer":
                    src = dg.SOURCES[part[0]["source"]]
                    res = tools.run_ahus(tool, images, tmp, src["layout"], seed=seed, target_num_samples=src["n"],
                                         workers=workers)
                else:
                    res = tools.run_oxford(tool, images, tmp, threads=workers, disable_tta=not oxford_tta,
                                           time_budget_s=max(60.0, budget_s - (time.time() - t_start)))
                secs = time.time() - t0
                crashed = "Traceback" in res.get("log_tail", "") and tool_name == "open-ecg-digitizer"
                if crashed:
                    print("TOOL CRASHED\n" + res["log_tail"], flush=True)
                log["chunks"].append({"seed": seed, "start": c0, "n_images": len(images), "seconds": round(secs, 1),
                                      "returncode": res.get("returncode"), "crashed": crashed})
                per_img = round(secs / max(1, len(images)), 2)
                results = list(pool.map(_score_item, [(base, tool_name, seed, it, str(tmp), crashed, per_img)
                                                      for it in part]))
                rows = [r for r, _, _ in results if r is not None]
                pages = [p for _, ps, _ in results for p in ps]
                signals = {r["key"]: e for r, _, e in results if r is not None and e is not None}
                np.savez_compressed(out / "signals" / f"{tool_name}_s{seed}_{group}_{c0:05d}.npz", **signals)
                _append(out / "metrics.jsonl", rows)
                if pages:
                    _append(out / "pages.jsonl", pages)
                ok = sum(r["status"] == "ok" for r in rows)
                med = np.nanmedian([r["mean_snr"] for r in rows]) if rows else float("nan")
                print(f"[{tool_name} s{seed} {group}] {c0 + len(part)}/{len(todo)} items, {len(rows)} scored, "
                      f"{ok} with output, median SNR {med:.2f} dB, {secs:.0f}s for {len(images)} images", flush=True)
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.rmtree(f"{tmp}_in", ignore_errors=True)
                if len(rows) < len(part) and not crashed:
                    log["stopped_by_budget"] = True  # the driver stopped part-way
                    break
    log["seconds"] = round(time.time() - t_start, 1)
    with open(out / f"run_{tool_name}_{group}.json", "w") as f:
        json.dump(log, f, indent=1)
    return log


def items_from_ids(base: str, keys: list[str]) -> list[dict]:
    """Rebuild items from keys like 'D0_000022_06' / 'D2_000001_01'."""
    out = []
    for k in keys:
        m = re.match(r"(D\d)_(\d+)_(\d+)$", k)
        src, rec, v = m.group(1), f"{m.group(1)}_{m.group(2)}", m.group(3)
        out += plan_items(base, src, [rec], (v,))
    return out


def load_signals(signal_dir: str | Path, tool: str, seed: int) -> dict[str, np.ndarray]:
    """All saved arrays of one tool and seed, {item key: [n, 12] mV}."""
    out = {}
    for p in sorted(Path(signal_dir).glob(f"{tool}_s{seed}_*.npz")):
        z = np.load(p)
        out.update({k: z[k] for k in z.files})
    return out


def seed_variability(out: str | Path, tool: str, seeds: tuple[int, ...], items: list[dict],
                     reference: dict[str, np.ndarray] | None = None) -> list[dict]:
    """Between-seed variation of the digitised signal, per item, over the printed window.

    mean_sd_mv: SD across seeds (ddof=1) at each printed sample finite in every seed, averaged over samples and
    leads. mean_pair_rms_mv: RMS difference between two seeds' outputs, averaged over pairs. snr_range_db: max - min
    of the item's mean SNR across seeds. reference: another run's signals for the first seed (reproducibility).
    """
    out = Path(out)
    sig = {s: load_signals(out / "signals", tool, s) for s in seeds}
    metrics = {}
    for r in _read_rows(out / "metrics.jsonl"):
        if r["tool"] == tool:
            metrics[(r["seed"], r["key"])] = r
    rows = []
    for it in items:
        k = it["key"]
        src = dg.SOURCES[it["source"]]
        have = [s for s in seeds if k in sig[s]]
        row = {"tool": tool, "key": k, "source": it["source"], "record": it["record"], "variant": it["variant"],
               "seeds": list(seeds), "n_seeds_with_output": len(have)}
        snrs = [metrics[(s, k)]["mean_snr"] for s in seeds if (s, k) in metrics]
        row["mean_snr_seeds"] = float(np.mean(snrs)) if snrs else None
        row["snr_range_db"] = float(np.max(snrs) - np.min(snrs)) if snrs else None
        if len(have) == len(seeds):
            stack = np.stack([sig[s][k].astype(np.float64) for s in seeds])  # [S, n, 12]
            mask = dg.printed_mask(src["layout"], stack.shape[1], src["fs"])
            common = mask & np.isfinite(stack).all(0)
            sd = np.std(stack, axis=0, ddof=1)
            row["mean_sd_mv"] = float(sd[common].mean()) if common.any() else None
            per_lead = [float(sd[common[:, j], j].mean()) if common[:, j].any() else None for j in range(12)]
            row["lead_sd_mv"] = per_lead
            pairs = [(a, b) for i, a in enumerate(range(len(seeds))) for b in range(i + 1, len(seeds))]
            row["mean_pair_rms_mv"] = float(np.mean([np.sqrt(np.mean((stack[a][common] - stack[b][common]) ** 2))
                                                     for a, b in pairs])) if common.any() else None
            row["share_common"] = float(common.sum() / mask.sum())
        if reference is not None and k in reference and k in sig[seeds[0]]:
            d = np.abs(reference[k].astype(np.float64) - sig[seeds[0]][k].astype(np.float64))
            same_nan = bool(np.array_equal(np.isnan(reference[k]), np.isnan(sig[seeds[0]][k])))
            row["seed42_matches_main_max_abs_mv"] = float(np.nanmax(d)) if same_nan and np.isfinite(d).any() else (
                0.0 if same_nan else float("inf"))
        rows.append(row)
    _append(out / "seed_variability.jsonl", rows)
    return rows


def _read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


# The sample, fixed before any result was seen (numpy default_rng(2026) over sorted record IDs):
SAMPLE = {
    "D0": {"records": 60, "variants": D0_VARIANTS},   # PTB-XL: all 10 image variants (01 and 14 are PDFs)
    "D1": {"records": 60, "variants": D1_VARIANTS},   # Emory: all 4 image variants (01 is a PDF)
    "D2": {"records": None, "variants": D2_VARIANTS},  # Akershus: all 266 ECGs, scanner + two phones, both pages
}
SEED_SUBSET = {"source": "D0", "records": 30, "variants": ("02", "04", "06", "10"), "seeds": (42, 43, 44)}


def standard_items(base: str, source: str) -> list[dict]:
    s = SAMPLE[source]
    return plan_items(base, source, sample_records(base, source, s["records"]), s["variants"])


def seed_items(base: str) -> list[dict]:
    """The seed subset: the first 30 (sorted) of the 60 sampled D0 records, so seed 42 repeats main-run images."""
    s = SEED_SUBSET
    recs = sample_records(base, s["source"], SAMPLE[s["source"]]["records"])[: s["records"]]
    return plan_items(base, s["source"], recs, s["variants"])
