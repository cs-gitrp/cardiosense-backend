"""Kaggle CPU notebook: evidence data from the served models (readings, embeddings, map; evidence/extract.py)."""
# %% [markdown]
# # Evidence data: what the served models say about every PTB-XL ECG
#
# For the product's evidence rooms (plan v2 features 21, 30, 31 and B3.4). Everything goes through the code and the
# five bundles the API serves, not the training code:
#
# 1. **Readings** of PTB-XL folds 9 and 10 (the full reading, as for an upload): probabilities, calls, quality,
#    routing. Fold 9 is for choices only; fold 10 for every reported number.
# 2. **Embeddings**: ECGFounder's penultimate layer for all 21,799 records (the served ONNX with one extra output).
# 3. **Probes** for familiarity: damaged copies of fold 10 and records from four external hospitals.
# 4. **The map**: PCA-128 int8, a 3D UMAP layout, neighbours and the familiarity calibration.
#
# Every rule (k = 15, PCA 128, the familiarity score, damage levels, sample sizes) was written down before this ran:
# docstrings of `evidence/extract.py` and `evidence/mapping.py` (17 Dec 2026).

# %% Setup
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "umap-learn"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = Path("/kaggle/working/evidence")
REG = Path("/kaggle/working/registry")


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return Path(hits[0]) if hits else None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# %% Assemble the five served bundles (bundle.json from this repo, model files from the bundle datasets, sha-checked)
from cardiosense_ml.evidence import extract  # noqa: E402

BUNDLES = {}
for name in extract.SERVED_ORDER:
    src = next((Path(p) for p in sorted(glob.glob(f"/kaggle/input/**/{name}/bundle.json", recursive=True))
                if "evidence-registry" in p), None)  # this repo's bundle.json (dataset cardiosense-evidence-registry)
    assert src is not None, f"{name}/bundle.json missing"
    d = REG / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, d / "bundle.json")
    for m in json.loads(src.read_text())["models"]:
        cands = [Path(p) for p in glob.glob(f"/kaggle/input/**/{m['file']}", recursive=True)]
        good = next((p for p in cands if sha(p) == m["sha256"]), None)
        assert good is not None, f"no file matching {name}/{m['file']}"
        if not (d / m["file"]).exists():
            os.symlink(good, d / m["file"])
    BUNDLES[name] = str(d)
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())
print(json.dumps(BUNDLES, indent=1))

# %% Inputs
db = one("ptbxl_database.csv")
assert db is not None, "PTB-XL is not attached"
PTBXL = db.parent
EXTERNAL = {k: v for k, v in {"georgia": one("Georgia"), "cpsc2018": one("Training_WFDB") or one("cpsc_2018"),
                               "shaoxing": one("WFDB_ShaoxingUniv"), "ningbo": one("WFDB_Ningbo")}.items()
            if v is not None}
print("PTB-XL  :", PTBXL)
print("external:", {k: str(v) for k, v in EXTERNAL.items()})
assert len(EXTERNAL) >= 3, "expected the external hospitals"

# %% Checks before the long run: cached reading == uncached, embedding copy == served ECGFounder (20 records)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cardiosense_ml import serving  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
emb_onnx = str(OUT / "ecgfounder_embed.onnx")
emb_name = extract.embedding_model(Path(BUNDLES["ptbxl71-combined-v1"]) / "ecgfounder.onnx", emb_onnx)
extract._init(BUNDLES, emb_onnx, emb_name)
meta = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
check = meta[meta.strat_fold == 10].index[:20]
worst_logit, same = 0.0, 0
for i in check:
    path = PTBXL / meta.loc[i, "filename_hr"]
    ecg = extract.ptbxl_ecg(path)
    a = extract.read_served(extract._W["reg"], ecg, cache=True)
    b = extract.read_served(extract._W["reg"], ecg, cache=False)
    same += int(np.array_equal(a["calls"], b["calls"]) and np.array_equal(a["p"], b["p"]) and a["status"] == b["status"])
    d = extract._W["reg"].primary
    fm = next(m for m in d.members if m["prep"] == "ecgfounder")
    x = serving.ecgfounder(ecg)[0]
    worst_logit = max(worst_logit, float(np.abs(d._raw(fm, x) - extract._embed(x)[1]).max()))
print(f"cached == uncached: {same}/20 | embedding copy vs served logits, max abs diff: {worst_logit:.2e}")
assert same == 20 and worst_logit < 1e-5
extract._W.clear()

# %% Passes 1-3 (readings, embeddings, probes): about an hour on 4 cores
report = extract.run(PTBXL, BUNDLES, EXTERNAL, OUT, workers=os.cpu_count() or 4)
print(json.dumps({k: v for k, v in report.items() if k != "codes"}, indent=1, default=str))

# %% [markdown]
# ## Fold-10 readings at a glance (served path)

# %%
from cardiosense_ml.evidence import stats  # noqa: E402

r = np.load(OUT / "readings.npz")
side = json.loads((OUT / "readings_meta.json").read_text())
codes = list(r["codes"])
folds = meta.loc[r["ecg_id"], "strat_fold"].to_numpy()
from cardiosense_ml.evidence import labels as L  # noqa: E402

m2, scp = L.load_meta(PTBXL)
y = L.multi_hot(m2.loc[r["ecg_id"]], codes)
for f in (9, 10):
    k = folds == f
    a = stats.auc_columns(y[k], r["p"][k])
    keep = np.isfinite(a)
    print(f"fold {f}: n={k.sum()} served macro AUC {np.nanmean(a):.4f} over {keep.sum()} statements;"
          f" light {np.nanmean(stats.auc_columns(y[k], r['p_light'][k])):.4f};"
          f" partial {np.nanmean(stats.auc_columns(y[k], r['p_partial'][k])):.4f}")
print(pd.Series([s["bundle"] for s in side]).value_counts())
print(pd.Series([s["status"] for s in side]).value_counts())

# %% The map: PCA-128 int8, UMAP 3D, neighbours, familiarity (rules: evidence/mapping.py)
from cardiosense_ml.evidence import build  # noqa: E402

try:
    mm = build.build_map(PTBXL, OUT, BUNDLES["ptbxl71-combined-v1"], OUT / "map")
    print(json.dumps({k: mm[k] for k in ("n", "total_bytes", "embedding", "layout", "agreement_fold10")},
                     indent=1)[:6000])
    print(json.dumps({k: v for k, v in mm["familiarity"].items() if k != "quantiles"}, indent=1))
except Exception:  # the extracted data is kept either way; the map can be rebuilt from it
    import traceback

    traceback.print_exc()

# %% A look at the map (fold 1-9 points by superclass, fold 10 placed)
try:
    import matplotlib.pyplot as plt

    c = np.fromfile(OUT / "map" / "coords_f32.bin", "<f4").reshape(-1, 3)
    s = np.fromfile(OUT / "map" / "superclass_u8.bin", np.uint8)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for k, nm in enumerate(L.SUPERCLASSES):
        ax[0].scatter(c[s == k, 0], c[s == k, 1], s=1, label=nm, alpha=0.5)
        ax[1].scatter(c[s == k, 0], c[s == k, 2], s=1, alpha=0.5)
    ax[0].legend(markerscale=8)
    plt.show()
except Exception as e:
    print("no plot:", e)

# %% Keep the output small: the embedding ONNX copy is rebuilt from the served file whenever needed
os.remove(emb_onnx)
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to(OUT)}")
