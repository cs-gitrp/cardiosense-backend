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
| `GET /v1/samples/{name}/analyze` | a demo ECG, inspected and read by the model, with the textbook criteria |
| `POST /v1/ecg/inspect` | upload (WFDB, CSV, JSON, NPY, EDF, Apple Watch, zip): signal for the viewer, every assumption made while reading, quality, measurements |
| `POST /v1/ecg/analyze` | the same plus the model's reading: per statement a probability, a call (likely / unlikely / can't tell: class-conditional conformal, each wrong for at most alpha of the true class), the best-F1 flag, test AUC; or the reason it declines. Plus `measured_findings`, `criteria` and `map` (below) |
| `POST /v1/ecg/perturb` | break it yourself: JSON `{"sample": "<demo name>", "seed": 0, "damage": {...}}` with any of `white_noise_mV` (0-1), `mains_50hz_mV` (0-1), `emg_burst_mV` (0-1), `wander_mV` (0-4), `leads_off` (flat), `leads_missing` (not recorded), `swap` (`LA-RA`, `RA-LL`, `LA-LL`); the damage functions are the ones the quality gate and swap check were validated with. Returns the analysis plus `perturbation` (the validated request) |
| `GET /v1/model`, `GET /v1/models` | the primary bundle, or all served bundles: statements, cut-offs, conformal fits, test numbers (per lead scenario), limitations |
| `GET /v1/clinical/form`, `POST /v1/clinical/predict`, `GET /v1/clinical/model` | Clinical Risk Lab (UCI, four hospitals, 1980s angiography referrals) |
| `GET /v1/evidence/subgroups[?code=]` | every finding's PTB-XL fold-10 numbers (served path) overall, by sex and by age band: AUC with 95% CI, sensitivity / specificity / PPV at the cut-off with the four counts, `n` and positives everywhere, `too_few` under 10 positives; macro AUC per group; calibration curves per finding group |
| `GET /v1/failures`, `GET /v1/failures/{code}` | failure gallery: per finding, fold-10 confident misses, false alarms and can't-tell positives, chosen by rule (never by hand), each with its labels, our probability, cut-off, call, quality and the likely reason; codes are case-insensitive |
| `GET /v1/map/meta` | the model's map: number of points, k, PCA/int8 quantisation, UMAP settings, familiarity calibration and its measured power, neighbour agreement, and the list of asset files with sizes and SHA-256 |

### Textbook criteria (`criteria` in every analysis)

Next to the model's reading, never instead of it: published ECG rules applied to the same measurements
(`ml/cardiosense_ml/criteria.py`). Thresholds are the published ones, fixed and never tuned: AHA/ACCF/HRS 2009 Parts
III-VI and the Fourth Universal Definition of MI (2018). Adding this field changed no other field (tested).

```
"criteria": {
  "version": "1",
  "rules": [{"rule": "complete_rbbb", "name": "...", "status": "met" | "not_met" | "not_measurable",
             "values": {...the numbers it used...}, "source": "guideline and the criteria in words",
             "statements": ["CRBBB"], "reason": "only when not measurable"}, ...],
  "statements": [{"code": "CRBBB", "rules": ["complete_rbbb"], "rules_verdict": "met", "model_call": "likely",
                  "model_probability": 0.92, "model_calls_it": true,
                  "agreement": "agree" | "model_only" | "rules_only" | "not_measurable" | null}, ...],
  "morphology": {"ok": true, "leads": {"V1": {"pattern": "rSR'", "r_mv": ..., "st60_mv": ..., ...}, ...},
                 "unusable": {"V6": "not recorded"}, "qrs_boundaries": {"source": "learned", ...}},
  "patient": {"sex": "m" | "f" | null, "age": ...}, "note": "..."
}
```

Rules: complete and incomplete RBBB and LBBB, non-specific IVCD, LAFB, LPFB, left and right axis deviation, LVH
(Sokolow-Lyon, Cornell by sex, either), RVH, low voltage (limb, chest), short PR, first-degree AV block, long QTc (by
sex), and pathological Q waves, ST elevation and ST depression in the inferior, anterior and lateral territories (two
contiguous leads; ST at J+60 ms against the PR baseline; V2-V3 ST thresholds by sex and age).

- `not_measurable` is never `not_met`: a missing, partly recorded or unreadable lead, a value marked `check`, a
  recording below 250 Hz, or a sex- or age-specific threshold that depends on what the file does not say (unknown
  sex counts as both sexes). With left bundle branch block, the Q-wave and ST rules are not applicable.
- `agreement`: the model "calls" a statement when its call is `likely` (or, where calls are not calibrated, when it
  is flagged); `null` when no model read the ECG or the model has no such statement.
- Validation against PTB-XL's cardiologists (folds 10 and 9): `ml/results/criteria_validation.json`, summarised in
  `ml/FINDINGS.md`.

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

### Where a new ECG lands (`map` in every analysis)

Every analysis of a full 12-lead ECG read by the combined bundle (or its wander twin) carries `map`, computed on the
server by `cardiosense_ml/evidence/place.py` with exactly the rules above (the combined bundle's ECGFounder, whichever
bundle reads the ECG; the committed `projection.npz`; every asset checked against `meta.json`'s SHA-256 on load):

```
"map": {"version": 1, "k": 15, "glow": 5,
        "position": [x, y, z],                       # in map units, [-1, 1]; the five nearest "glow"
        "neighbours": [{"ecg_id": 1234, "fold": 3, "distance": 9.81, "dominant": "AFIB", "superclass": "CD",
                        "labels": ["AFIB", "..."]}, ...15, nearest first, folds 1-9 only],
        "familiarity": {"score": 11.2, "percentile": 57.1, "unfamiliar": false, "unfamiliar_above_percentile": 99}}
```

`null` for anything else (light or partial readings, refused readings, a server without the map) and if the placement
fails: it never fails or changes the reading. It runs alongside the model's reading in its own thread (one extra
ECGFounder pass, about 0.13 s on CPU, plus 0.04 s of search); on the PC the median analysis of the 11 demos went from
0.369 s to 0.382 s. The embedding model is a second ONNX Runtime session of ECGFounder (about 130 MB of memory).
Checked against the evidence job: the demo ECGs (fold 10) give the job's int8 vectors and positions exactly, and 100
random fold-10 records are placed where the job placed them (`ml/tests/test_evidence_place.py`). Familiarity is weak
(AUC 0.64 for external hospitals, 0.50 for baseline wander: `ml/FINDINGS.md`, 17 Dec 2026): show it as a rare extra
signal, never as the reason for "can't tell".
