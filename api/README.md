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
| `POST /v1/ecg/analyze` | the same plus the model's reading: per statement a probability, a call (likely / unlikely / can't tell: class-conditional conformal, each wrong for at most alpha of the true class), the best-F1 flag, test AUC; or the reason it declines. Plus `measured_findings` and `criteria` (below) |
| `POST /v1/ecg/perturb` | break it yourself: JSON `{"sample": "<demo name>", "seed": 0, "damage": {...}}` with any of `white_noise_mV` (0-1), `mains_50hz_mV` (0-1), `emg_burst_mV` (0-1), `wander_mV` (0-4), `leads_off` (flat), `leads_missing` (not recorded), `swap` (`LA-RA`, `RA-LL`, `LA-LL`); the damage functions are the ones the quality gate and swap check were validated with. Returns the analysis plus `perturbation` (the validated request) |
| `GET /v1/model`, `GET /v1/models` | the primary bundle, or all served bundles: statements, cut-offs, conformal fits, test numbers (per lead scenario), limitations |
| `GET /v1/clinical/form`, `POST /v1/clinical/predict`, `GET /v1/clinical/model` | Clinical Risk Lab (UCI, four hospitals, 1980s angiography referrals) |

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

If the model file is missing or is a git LFS pointer, the API stays up and says no model is loaded (503 on
`/v1/model`, `"unavailable"` in analyses). Run `git lfs pull` before deploying.
