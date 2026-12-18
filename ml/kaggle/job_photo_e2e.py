"""Kaggle CPU job (internet on): photo reading end to end, through the API's own POST /v1/ecg/image, with the real
digitiser at full working size (Open-ECG-Digitizer 345f44e, resample 3000, as in the benchmark), on real
ECG-Image-Database D0 pages (PTB-XL fold 10) of every kind: clean render, colour scan, phone photo, phone photo of a
monitor, crumpled paper, and the PDF. A home PC cannot hold the tool at this size (about 3.5 GB+); this job can.

Inputs: dataset `cardiosense-photo-src` (api/, ml/cardiosense_ml, the light + partial bundles, demo samples) and
`physionet/ecg-image-database`. Output /kaggle/working/photo_e2e.json (one row per image: HTTP status, refusal code,
timings, the routed model and lead scenario, the reading's status, per-lead image quality, the Challenge SNR of the
digitised signal against the true PTB-XL signal on the printed window, the header read), overlay PNGs for a few.
"""
# %% [markdown]
# ## 1. Code and data
# The backend code comes from the `cardiosense-photo-src` dataset; the ECG images from PhysioNet's ECG-Image-Database.

# %%
import glob
import json
import os
import subprocess
import sys
import time

T0 = time.time()
SRC = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/api/main.py", recursive=True)[0]))
sys.path[:0] = [os.path.join(SRC, "ml"), SRC]
print("backend at", SRC)
from cardiosense_ml.vision import bench, tools  # noqa: E402

BASE = bench.database_root()
RECORDS = ["D0_010806", "D0_011788", "D0_012618", "D0_012785", "D0_013129"]
VARIANTS = {"02": "clean render", "04": "colour scan", "06": "phone photo", "07": "photo of a monitor",
            "10": "crumpled paper", "01": "PDF"}
RECORDS = [r for r in RECORDS if os.path.isdir(f"{BASE}/D0/{r}")] or bench.sample_records(BASE, "D0", 5, folds=(10,))
print(RECORDS)

# %% [markdown]
# ## 2. The digitiser in its own environment, and the API's runtime
# `tools.setup` clones the pinned commit, checks the weights' SHA-256 and builds the tool's venv (Python 3.12,
# CPU torch). The API runs in this notebook's Python with its own libraries; the digitiser runs as a child process
# (`photo.SubprocessDigitiser`), exactly as on a small server.

# %%
tool = tools.setup(tools.AHUS)
subprocess.run([tool.python, "-m", "pip", "--version"], check=False)
pkgs = ["fastapi", "starlette", "python-multipart", "onnxruntime", "neurokit2", "wfdb", "httpx", "pypdfium2",
        "pi-heif", "pyclipper", "shapely", "psutil"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
# the wheel says Python < 3.13 (Kaggle runs 3.13); it is pure Python on top of ONNX Runtime, so allow it here
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python",
                "rapidocr_onnxruntime==1.4.4"], check=True)
os.environ.update({
    "CARDIOSENSE_DIGITISER": "subprocess", "CARDIOSENSE_DIGITISER_DIR": str(tool.root),
    "CARDIOSENSE_DIGITISER_PYTHON": tool.python, "CARDIOSENSE_DIGITISER_RESAMPLE": "3000",
    "CARDIOSENSE_DIGITISER_THREADS": "4", "CARDIOSENSE_DIGITISER_TIMEOUT": "900", "CARDIOSENSE_WARM_UP": "0",
    "CARDIOSENSE_RATE_PER_MINUTE": "100000",
    "CARDIOSENSE_MODEL": os.path.join(SRC, "ml", "registry", "ptbxl71-light-v1"),
    "CARDIOSENSE_EXTRA_MODELS": os.path.join(SRC, "ml", "registry", "ptbxl71-partial-v1"),
})
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)
print(client.get("/v1/image/status").json())

# %% [markdown]
# ## 3. Every image through POST /v1/ecg/image
# A page refused as "layout not recognised" is sent again with layout=3x4, as the website would after the person
# picks it. SNR: the PhysioNet Challenge 2024 SNR (`vision/metrics.py`, reproduced exactly) of the served signal
# against the true signal, on the printed window only.

# %%
import numpy as np  # noqa: E402

from cardiosense_ml.vision import digitisers as dg  # noqa: E402
from cardiosense_ml.vision import metrics as mt  # noqa: E402
from cardiosense_ml.io.ecg import LEADS  # noqa: E402

rows = []
for rec in RECORDS:
    true, fs = bench.load_truth(BASE, "D0", rec)
    mask = dg.printed_mask("3x4", true.shape[0], fs)
    for v, kind in VARIANTS.items():
        paths = glob.glob(f"{BASE}/D0/{rec}/{rec}_{v}.*")
        if not paths:
            continue
        data = open(paths[0], "rb").read()
        for layout in (None, "3x4"):
            t = time.time()
            r = client.post("/v1/ecg/image", files={"file": (os.path.basename(paths[0]), data)},
                            data={"layout": layout} if layout else {})
            j = r.json()
            row = {"record": rec, "variant": v, "kind": kind, "layout_given": layout, "http": r.status_code,
                   "seconds": round(time.time() - t, 1)}
            if r.status_code != 200:
                row.update({"code": j.get("code"), "error": j.get("error")})
                rows.append(row)
                print(row, flush=True)
                if j.get("code") == "layout_unknown":
                    continue
                break
            d = j["diagnosis"]
            sig = np.array([[np.nan if x is None else x for x in s] for s in j["display"]["signal"]], float)
            n = min(len(sig), len(true))
            sc = mt.score(true[:n], sig[:n], mask[:n], fs, LEADS)
            row.update({"timings": j["timings"], "status": d["status"], "model": (d.get("model") or {}).get("name"),
                        "scenario": (d.get("leads") or {}).get("scenario"),
                        "quality_verdict": (d.get("quality") or {}).get("verdict"),
                        "layout": j["image"]["layout"], "layout_detail": j["image"]["layout_detail"],
                        "lead_quality": j["image"]["quality"]["leads"],
                        "snr_db": sc["snr"], "snr_mean_db": sc["mean_snr"], "recovered_mean": sc["mean_recovered"],
                        "top": [(s["code"], round(s["probability"], 3), s["call"]) for s in d.get("statements", [])[:5]],
                        "header": j["printout"].get("header"), "statements": j["printout"].get("statements"),
                        "measured_vs_printed": j["printout"].get("measured_vs_printed")})
            rows.append(row)
            print({k: row[k] for k in ("record", "variant", "http", "seconds", "status", "scenario", "snr_mean_db")},
                  flush=True)
            if v in ("06", "10") and rec == RECORDS[0]:
                from PIL import Image, ImageDraw

                im = Image.open(paths[0]).convert("RGB")
                dr = ImageDraw.Draw(im)
                for lead, g in j["image"]["leads"].items():
                    for b in g["boxes"]:
                        dr.polygon([tuple(p) for p in b], outline=(0, 0, 255))
                    for tr in g["traces"]:
                        dr.line([tuple(p) for p in tr], fill=(0, 170, 0), width=4)
                im.thumbnail((1600, 1600))
                im.save(f"/kaggle/working/overlay_{rec}_{v}.png")
            break
json.dump(rows, open("/kaggle/working/photo_e2e.json", "w"), indent=1, default=str)

# %% [markdown]
# ## 4. Summary per kind of image

# %%
import pandas as pd  # noqa: E402

df = pd.DataFrame([{k: r.get(k) for k in ("kind", "layout_given", "http", "code", "seconds", "status", "scenario",
                                            "snr_mean_db")} for r in rows])
print(df.to_string())
ok = df[df.http == 200]
print(ok.groupby("kind")[["seconds", "snr_mean_db"]].median())
print("total", round((time.time() - T0) / 60, 1), "min")
