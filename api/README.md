# CardioSense API v2

Research demonstration, not a medical device. Separate from the old `app/`, which serves the live site until the
rebuild ships.

## Run

```
pip install -r api/requirements.txt          # no PyTorch/TensorFlow: models are served from ONNX bundles
uvicorn api.main:app --port 8000             # from the backend root; ml/ must be on PYTHONPATH (see tests/conftest.py)
pytest -q api/tests                           # needs api/requirements-dev.txt
```

Measured on 12 Dec 2026 in a clean environment with only `api/requirements.txt`: 23 API tests pass, and the process
holds about 245 MB after analysing three ECGs and a clinical estimate.

## Endpoints

| | |
| --- | --- |
| `GET /health` | status and version |
| `GET /v1/samples`, `GET /v1/samples/{name}` | demo ECGs (PTB-XL fold 10, CC BY 4.0), inspected |
| `GET /v1/samples/{name}/analyze` | a demo ECG, inspected and read by the model |
| `POST /v1/ecg/inspect` | upload (WFDB, CSV, JSON, NPY, EDF, Apple Watch, zip): signal for the viewer, every assumption made while reading, quality, measurements |
| `POST /v1/ecg/analyze` | the same plus the model's reading: per statement a probability, a call (likely / unlikely / can't tell: class-conditional conformal, each wrong for at most alpha of the true class), the best-F1 flag, test AUC; or the reason it declines |
| `GET /v1/model`, `GET /v1/models` | the primary bundle, or all served bundles: statements, cut-offs, conformal fits, test numbers (per lead scenario), limitations |
| `GET /v1/clinical/form`, `POST /v1/clinical/predict`, `GET /v1/clinical/model` | Clinical Risk Lab (UCI, four hospitals, 1980s angiography referrals) |
| `GET /v1/evidence/subgroups[?code=]` | every finding's PTB-XL fold-10 numbers (served path) overall, by sex and by age band: AUC with 95% CI, sensitivity / specificity / PPV at the cut-off with the four counts, `n` and positives everywhere, `too_few` under 10 positives; macro AUC per group; calibration curves per finding group |
| `GET /v1/failures`, `GET /v1/failures/{code}` | failure gallery: per finding, fold-10 confident misses, false alarms and can't-tell positives, chosen by rule (never by hand), each with its labels, our probability, cut-off, call, quality and the likely reason; codes are case-insensitive |
| `GET /v1/map/meta` | the model's map: number of points, k, PCA/int8 quantisation, UMAP settings, familiarity calibration and its measured power, neighbour agreement, and the list of asset files with sizes and SHA-256 |

Every error has the same shape: `{"error": "...", "problems": [...]}` (`problems` when there are several).
Uploads: 25 MB, enforced while the bytes arrive. Nothing uploaded is stored or logged.

## Settings (environment)

| | default | |
| --- | --- | --- |
| `CARDIOSENSE_MODEL` | `ml/registry/ptbxl71-combined-v1` | model bundle folder (`bundle.json` + `model.onnx`, checked by SHA-256 on load) |
| `CARDIOSENSE_EXTRA_MODELS` | `ptbxl71-light-v1`, `ptbxl71-partial-v1`, `ptbxl71-combined-wander-v1`, `ptbxl71-light-wander-v1` | more bundles, comma-separated; ECGs with missing leads go to the first that accepts them, and the reading reports that model's test AUC for such recordings. A bundle with a `route` (the two `-wander` ones) is never chosen on its own: it takes over from the bundle it replaces when the ECG's baseline wander is above its threshold (0.40 mV), and the reading says so under `routing` |
| `CARDIOSENSE_ORIGINS` | `http://localhost:3000` | allowed browser origins, comma-separated |
| `CARDIOSENSE_RATE_PER_MINUTE` | 30 | POSTs per client per minute on `/v1/ecg/` and `/v1/clinical/predict` (per worker process) |
| `CARDIOSENSE_PROXY_HOPS` | 0 | proxies in front that append to X-Forwarded-For; 0 = use the socket address |
| `CARDIOSENSE_SAMPLES` | `ml/samples` | demo ECG folder |
| `CARDIOSENSE_EVIDENCE` | `ml/results/evidence` | evidence files (`subgroups.json`, `failures.json`, `map/meta.json`); 503 on those endpoints when absent |

If the model file is missing or is a git LFS pointer, the API stays up and says no model is loaded (503 on
`/v1/model`, `"unavailable"` in analyses). Run `git lfs pull` before deploying.

## The model's map (static assets, not served by the API)

`ml/results/evidence/map/` holds the map the website loads as static files (the API only serves `meta.json`, at
`GET /v1/map/meta`). Copy the folder to the website's static assets as is; `meta.json` lists every file with its
dtype, shape, byte size and SHA-256. All binaries are little-endian, row-major, one row per PTB-XL record in the same
order:

| file | per record | |
| --- | --- | --- |
| `embeddings_int8.bin` | 128 x int8 | PCA-128 of ECGFounder embeddings; z = q * scale + offset (`meta.quantisation`) |
| `coords_f32.bin` | 3 x float32 | 3D position in [-1, 1] (UMAP on folds 1-9; fold 10 placed by its 15 neighbours) |
| `ecg_id_i32.bin`, `fold_u8.bin` | int32, uint8 | PTB-XL id and fold (1-8 train, 9 calibration, 10 test: never training data) |
| `dominant_u8.bin`, `superclass_u8.bin` | uint8 | index into `meta.statements` / `meta.superclasses`; 255 none |
| `labels_bits_u8.bin` | 9 x uint8 | every statement, packed bits (little bit order) |
| `age_u8.bin`, `sex_u8.bin` | uint8 | age (90 = 90 or older), sex 0 male / 1 female; 255 unknown |
| `projection.npz` | | server side only: 1024 -> 128 projection for embedding a new ECG |

A new ECG: embed on the server (ECGFounder penultimate layer, as `cardiosense_ml/evidence/extract.py`), project and
quantise with `projection.npz`, then in the browser: exact Euclidean search on dequantised vectors; place at the
distance-weighted mean (w = 1 / (d + 1e-6)) of the 15 nearest fold 1-9 points; familiarity = mean distance to the 15
nearest fold 1-8 points, as a percentile through `meta.familiarity.quantiles` ("doesn't look like the ones we learned
from" above the 99th). Built by `python -m cardiosense_ml.evidence.build` (rules in `evidence/mapping.py`).
