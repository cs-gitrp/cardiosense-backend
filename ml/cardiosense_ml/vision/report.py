"""Digitisation benchmark report: one results JSON and the figures, from the Kaggle jobs' metrics files.

Usage: python -m cardiosense_ml.vision.report <job output dir> [<job output dir> ...] --out results/digitisation

Inputs (written by bench.py / job_digit_*.py): `metrics.jsonl` (one line per scored item), `pages.jsonl` (D2 pages),
`seed_variability.jsonl` (the seed job), `run_*.json` (tool versions, timings).

Conventions, stated in the results file too:
- One image = one item for D0/D1; one ECG (limb page + chest page) = one item for D2.
- Image-level value of a metric = mean over the 12 leads, each lead scored over its printed window only.
- SNR of an item with no output is 0 dB in every lead (the Challenge's rule); r and RMSE are undefined there and
  are summarised over items with output only, with their own n.
- Main tables use seed 42 (the Open-ECG-Digitizer default); other seeds feed the seed-variability section only.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import results as results_io

METRICS = ("mean_snr", "mean_snr_head", "mean_snr_noshift", "mean_r", "mean_rmse_mv", "mean_recovered")
MAIN_SEED = 42
TOOL_LABEL = {"open-ecg-digitizer": "Open-ECG-Digitizer (Akershus)", "oxford-ecg-digitiser": "ECG-Digitiser (Oxford)"}
TOOL_COLOUR = {"open-ecg-digitizer": "#257de0", "oxford-ecg-digitiser": "#f47230"}  # categorical slots 1, 2


def _read_jsonl(paths) -> list[dict]:
    rows = []
    for p in paths:
        p = Path(p)
        if p.exists():
            rows += [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    return rows


def _dedupe(rows: list[dict]) -> list[dict]:
    """A (tool, seed, key) scored twice (a resumed job) counts once: the last line wins."""
    seen = {}
    for r in rows:
        seen[(r["tool"], r["seed"], r["key"])] = r
    return list(seen.values())


def describe(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "mean": None}
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "median": round(float(med), 4), "q25": round(float(q25), 4),
            "q75": round(float(q75), 4), "mean": round(float(v.mean()), 4)}


def summarise_group(rows: list[dict]) -> dict:
    n = len(rows)
    no_out = sum(r["status"] == "no_output" for r in rows)
    missing = sum(r["status"] == "image_missing" for r in rows)
    scored = [r for r in rows if r["status"] != "image_missing"]
    out = {"n_items": n, "n_scored": len(scored), "n_no_output": no_out, "n_image_missing": missing,
           "failure_rate": round(no_out / len(scored), 4) if scored else None}
    for m in METRICS:
        out[m] = describe([r[m] for r in scored])
    return out


def per_lead(rows: list[dict]) -> dict:
    leads = rows[0]["leads"]
    return {lead: describe([r["snr"][j] for r in rows if r["status"] != "image_missing"])
            for j, lead in enumerate(leads)}


def build(rows: list[dict], pages: list[dict], seedvar: list[dict], runs: list[dict]) -> dict:
    rows = _dedupe(rows)
    main = [r for r in rows if r["seed"] == MAIN_SEED]
    by = defaultdict(list)
    for r in main:
        by[(r["tool"], r["source"], r["variant"])].append(r)
        by[(r["tool"], r["source"], "all")].append(r)
    table = defaultdict(lambda: defaultdict(dict))
    for (tool, src, var), rs in sorted(by.items()):
        table[tool][src][var] = summarise_group(rs)
    leads = {tool: {src: per_lead(by[(tool, src, "all")]) for src in table[tool]} for tool in table}
    page_fail = defaultdict(lambda: [0, 0])
    for p in pages:
        if p["seed"] == MAIN_SEED:
            k = f"{p['tool']}|{p['key'][-2:]}|{p['page']}"
            page_fail[k][0] += p["status"] == "no_output"
            page_fail[k][1] += 1
    out = {
        "conventions": {
            "item": "D0/D1: one image; D2: one ECG = limb page + chest page of the same capture variant",
            "image_value": "mean over the leads with a defined SNR, each scored only over the time window printed on the page (a lead whose D2 page image is missing from the database is not scored; an exact copy would score NaN in the Challenge code)",
            "snr": "PhysioNet Challenge 2024 SNR (helper_code.py at 9af7dfb, the scored version): alignment within "
                   "0.5 s and 1 mV, alpha penalty for missing samples, 0 dB when nothing is output",
            "snr_head": "same, with the current evaluation-2024 head (1a51354, Oct 2025), whose shift code drops "
                        "early estimates",
            "snr_noshift": "same, alignment off (evaluate_model.py -n)",
            "r_rmse": "after the Challenge alignment; items with output only",
            "recovered": "share of printed samples with a finite output, before alignment",
            "main_seed": MAIN_SEED,
            "d0_folds": "D0 records are PTB-XL ecg_ids; the D0 sample is drawn from PTB-XL fold 10 (test) only, so "
                        "classifier results on these digitised signals are not memorised (classifiers trained on "
                        "folds 1-8)",
            "summary": "median and interquartile range over items",
        },
        "by_tool_source_variant": table,
        "per_lead_snr": leads,
        "d2_page_failures": {k: {"no_output": a, "n": b, "rate": round(a / b, 4)} for k, (a, b) in page_fail.items()},
        "runs": runs,
        "d0_ptbxl_folds_of_scored_items": {str(k): v for k, v in sorted(
            Counter(r.get("ptbxl_fold") for r in main if r["source"] == "D0").items(), key=lambda kv: str(kv[0]))},
    }
    if seedvar:
        out["seed_variability"] = summarise_seeds(seedvar)
    return json.loads(json.dumps(out, default=lambda o: dict(o)))


def summarise_seeds(seedvar: list[dict]) -> dict:
    ok = [s for s in seedvar if s.get("n_seeds_with_output") == len(s.get("seeds", []))]
    by_var = defaultdict(list)
    for s in ok:
        by_var[s["variant"]].append(s)
        by_var["all"].append(s)
    res = {"n_items": len(seedvar), "n_items_all_seeds_output": len(ok),
           "n_items_output_differs_in_presence": sum(0 < s.get("n_seeds_with_output", 0) < len(s.get("seeds", []))
                                                     for s in seedvar)}
    for v, ss in sorted(by_var.items()):
        res[v] = {"n": len(ss),
                  "between_seed_sd_mv": describe([s["mean_sd_mv"] for s in ss]),
                  "between_seed_rms_diff_mv": describe([s["mean_pair_rms_mv"] for s in ss]),
                  "snr_range_db": describe([s["snr_range_db"] for s in ss]),
                  "share_identical": round(float(np.mean([s["mean_sd_mv"] == 0 for s in ss])), 4)}
    repro = [s["seed42_matches_main_max_abs_mv"] for s in seedvar if s.get("seed42_matches_main_max_abs_mv") is not None]
    if repro:
        res["seed42_vs_main_run_max_abs_diff_mv"] = float(np.max(repro))
        res["seed42_vs_main_run_n"] = len(repro)
    return res


def figures(rows: list[dict], seedvar: list[dict], out: Path) -> list[str]:
    from ..plots import _save, plt

    rows = [r for r in _dedupe(rows) if r["seed"] == MAIN_SEED and r["status"] != "image_missing"]
    tools = [t for t in TOOL_LABEL if any(r["tool"] == t for r in rows)]
    groups = sorted({(r["source"], r["variant"]) for r in rows})
    made = []
    for metric, ylabel, name in (("mean_snr", "SNR (dB), Challenge 2024 definition", "snr_by_variant"),
                                 ("mean_recovered", "Share of printed window recovered", "recovered_by_variant")):
        fig, ax = plt.subplots(figsize=(max(6.0, 0.55 * len(groups) * len(tools) + 1.5), 3.4))
        width = 0.8 / max(1, len(tools))
        for i, tool in enumerate(tools):
            data, pos = [], []
            for g, (src, var) in enumerate(groups):
                v = [r[metric] for r in rows if r["tool"] == tool and r["source"] == src and r["variant"] == var]
                v = [x for x in v if x is not None and np.isfinite(x)]
                if v:
                    data.append(v)
                    pos.append(g + (i - (len(tools) - 1) / 2) * width)
            if not data:
                continue
            bp = ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True, showfliers=False,
                            medianprops={"color": "#191919", "lw": 1.2}, whiskerprops={"lw": 0.8},
                            capprops={"lw": 0.8})
            for b in bp["boxes"]:
                b.set(facecolor=TOOL_COLOUR[tool], alpha=0.75, lw=0.6)
            ax.plot([], [], "s", color=TOOL_COLOUR[tool], label=TOOL_LABEL[tool])
        ax.set_xticks(range(len(groups)), [f"{s}\n{v}" for s, v in groups], fontsize=7)
        ax.set(ylabel=ylabel, xlabel="Source and image variant (see image_variants.json)")
        if metric == "mean_snr":
            ax.axhline(0, color="#666666", lw=0.6)
        ax.legend(fontsize=7, frameon=False, loc="best")
        made.append(_save(fig, out, name).name)
    if seedvar:
        ok = [s for s in seedvar if s.get("n_seeds_with_output") == len(s.get("seeds", []))]
        if ok:
            fig, ax = plt.subplots(figsize=(4.6, 3.4))
            ax.scatter([s["mean_snr_seeds"] for s in ok], [s["mean_sd_mv"] for s in ok], s=14, alpha=0.7,
                       color=TOOL_COLOUR["open-ecg-digitizer"], edgecolor="white", lw=0.4)
            ax.set(xlabel="SNR (dB), mean over seeds", ylabel="Between-seed SD of the signal (mV)",
                   title="Open-ECG-Digitizer: seed-to-seed variation")
            ax.set_yscale("symlog", linthresh=1e-3)
            made.append(_save(fig, out, "seed_variability_vs_snr").name)
    return made


def seed_analysis(dirs: list[Path], tool: str = "open-ecg-digitizer") -> list[dict]:
    """Between-seed variation from the job outputs: seeds other than 42 come from the seed job; seed 42 of the same
    images from the main run (the seed job's own seed-42 repeats are the cross-session reproducibility reference)."""
    from . import bench

    rows = _dedupe(_read_jsonl(d / "metrics.jsonl" for d in dirs))
    extra = [r for r in rows if r["tool"] == tool and r["seed"] != MAIN_SEED]
    if not extra:
        return []
    seeds = (MAIN_SEED,) + tuple(sorted({r["seed"] for r in extra}))
    items = list({r["key"]: {k: r[k] for k in ("key", "source", "record", "variant")} for r in extra}.values())
    seed_dirs = [d for d in dirs if any((d / "signals").glob(f"{tool}_s{seeds[1]}_*.npz"))]
    reference = {}
    for d in seed_dirs:
        reference.update(bench.load_signals(d / "signals", tool, MAIN_SEED))
    ordered = seed_dirs + [d for d in dirs if d not in seed_dirs]  # main-run seed 42 loaded last, so it wins
    return bench.seed_variability(ordered, tool, seeds, items, reference=reference or None)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="results/digitisation")
    a = ap.parse_args(argv)
    dirs = [Path(d) for d in a.dirs]
    rows = _read_jsonl(d / "metrics.jsonl" for d in dirs)
    pages = _read_jsonl(d / "pages.jsonl" for d in dirs)
    seedvar = _read_jsonl(d / "seed_variability.jsonl" for d in dirs) or seed_analysis(dirs)
    runs = [json.loads(p.read_text()) for d in dirs for p in sorted(d.glob("run_*.json"))]
    payload = build(rows, pages, seedvar, runs)
    out = Path(a.out)
    payload["figures"] = figures(rows, seedvar, out / "figures")
    payload["source_dirs"] = [d.name for d in dirs]
    import gzip

    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "per_image_metrics.jsonl.gz", "wt") as f:  # every summary number rebuilds from this
        for r in _dedupe(rows):
            f.write(json.dumps(r) + "\n")
    if seedvar:
        (out / "seed_variability.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seedvar))
    payload["per_image_file"] = "per_image_metrics.jsonl.gz"
    path = results_io.write(out, "digitisation_bench", payload)
    print(path)


if __name__ == "__main__":
    main()
