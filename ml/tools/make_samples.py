"""Build the demo ECGs from PTB-XL fold 10 (held out from all training), in millivolts, three formats each.

Usage: python ml/tools/make_samples.py <picked.json> <folder with the 500 Hz .hea/.dat files> <out folder> [--all-formats]

The repo keeps only the compact WFDB originals; --all-formats also writes CSV and JSON (3 decimals = 1 uV, the
resolution PTB-XL is stored at) for the website's downloads.

Each sample is read back through the product's own input layer, quality gate and measurements, so a sample that
the product would mis-read cannot slip in. PTB-XL is CC BY 4.0: the README written here carries the attribution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiosense_ml.io.ecg import LEADS  # noqa: E402
from cardiosense_ml.io.readers import read_ecg  # noqa: E402
from cardiosense_ml.measure import measure, quality  # noqa: E402

ATTRIBUTION = ("Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a large publicly "
               "available electrocardiography dataset (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45 "
               "(CC BY 4.0)")


def main(picked_json: str, src: str, out: str, all_formats: bool = False) -> None:
    picks = json.loads(Path(picked_json).read_text())
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in picks:
        stem = Path(p["file"]).name
        files = {f"{stem}{ext}": (Path(src) / f"{stem}{ext}").read_bytes() for ext in (".hea", ".dat")}
        ecg = read_ecg(files)
        assert ecg.fs == 500 and not ecg.missing, (stem, ecg.summary())
        q = quality(ecg.signal, 500)
        m = measure(ecg.signal, 500)
        name = f"ptbxl{p['ecg_id']:05d}_{p['label'].lower()}"
        for f, data in files.items():  # WFDB, renamed consistently
            (out_p / f.replace(stem, name)).write_bytes(data.replace(stem.encode(), name.encode()) if f.endswith(".hea") else data)
        if all_formats:
            write_extra(out_p, name, ecg, p)
        rows.append({"name": name, "label": p["label"], "description": p["description"], "age": p["age"], "sex": p["sex"],
                     "quality": q["verdict"], "heart_rate_bpm": round(m.get("heart_rate_bpm", float("nan")), 1),
                     "qrs_ms": round(m.get("qrs_ms", float("nan"))), "check": m.get("check", [])})
        print(rows[-1], flush=True)
    write_readme(out_p, rows, all_formats)


def write_extra(out_p: Path, name: str, ecg, p: dict) -> None:
    t_ms = np.arange(len(ecg.signal)) * 2  # 500 Hz
    csv = "ms," + ",".join(LEADS) + "\n" + "\n".join(
        f"{t}," + ",".join(f"{v:.3f}" for v in row) for t, row in zip(t_ms, ecg.signal))
    (out_p / f"{name}.csv").write_text(csv)
    (out_p / f"{name}.json").write_text(json.dumps({
            "source": "PTB-XL 1.0.3, fold 10 (held out)", "ecg_id": p["ecg_id"], "fs": 500, "units": "mV",
            "leads": list(LEADS), "label": p["label"], "description": p["description"],
        "scp_codes": p["scp_codes"], "signal": np.round(ecg.signal, 3).tolist()}))


def write_readme(out_p: Path, rows: list[dict], all_formats: bool) -> None:
    formats = "WFDB (`.hea` + `.dat`), CSV (time in ms + 12 leads) and JSON" if all_formats else \
        "WFDB (`.hea` + `.dat`); `make_samples.py --all-formats` adds CSV and JSON"
    lines = ["# Demo ECGs", "", f"{len(rows)} real 12-lead ECGs from PTB-XL fold 10, which no CardioSense model is trained on. "
             f"500 Hz, 10 s, millivolts. Formats: {formats}.",
             "", "| File | Cardiologist label | Age | Sex | Quality gate | Heart rate | QRS |", "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| `{r['name']}` | {r['description']} | {r['age']} | {r['sex']} | {r['quality']} | {r['heart_rate_bpm']} bpm | "
              f"{r['qrs_ms']} ms{' (check)' if 'qrs_ms' in r['check'] else ''} |" for r in rows]
    lines += ["", "Heart rate and QRS are CardioSense's own measurements, shown as a check that the files read correctly. "
              "'(check)' marks a value outside the physiological range: a known measurement failure, not a finding.",
              "", "For research and demonstration only; not for clinical use.", "", f"Source: {ATTRIBUTION}"]
    (out_p / "README.md").write_text("\n".join(lines) + "\n")
    (out_p / "index.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4], all_formats="--all-formats" in sys.argv)
