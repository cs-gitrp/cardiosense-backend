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
| `POST /v1/ecg/watch` | watch ECGs: per strip, the beats and their classes, rate, irregularity, noise per 5 s, the reason for the watch's label, the lead-I rhythm reading and a display signal; errors per file (see below) |
| `GET /v1/watch/model` | the beat classifier's card (AAMI test numbers, limitations), the rhythm model's lead-I numbers, the rules' sources |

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
| `CARDIOSENSE_BEAT_MODEL` | `ml/registry/beats-mitbih-v1` | beat classifier bundle for watch strips (SHA-256 checked) |
| `CARDIOSENSE_WATCH_RHYTHM_MODEL` | `ml/registry/ptbxl71-partial-v1` | the model that reads lead I of watch strips for rhythm |

If the model file is missing or is a git LFS pointer, the API stays up and says no model is loaded (503 on
`/v1/model`, `"unavailable"` in analyses). Run `git lfs pull` before deploying.

## Watch ECGs: `POST /v1/ecg/watch`

Multipart, field `files` (repeat it): the Apple Health `export.zip` (only `apple_health_export/electrocardiograms/*`
is unpacked; `export.xml` is never read), loose Apple ECG CSVs, watch PDFs (Apple, Kardia, Samsung, Withings, Fitbit:
read from their vector tracing; a PDF whose tracing is a picture gets "Not supported yet"), or a zip of those. At most
200 files and 200 strips; the same 25 MB body limit and rate limit as the other POSTs. A full Apple export is usually
far over 25 MB because of `export.xml`: the website should pick the `electrocardiograms` folder out of the zip in
the browser and send only those files (a 30 s strip is about 150 kB).

`200`:

```
{
  "strips": [ {                                   sorted by recording time
     "file", "vendor", "recorded" (ISO 8601), "source": "csv" | "pdf-vector", "seconds", "fs", "lead",
     "watch": {"label": "Inconclusive", "kind": sinus|af|high_rate|low_rate|poor_recording|inconclusive|
               unclassified|other|unknown, "classified", "software_version", "device"},
     "beats": {"list": [{"t": s, "class": "N"|"S"|"V", "p": [pN, pS, pV]}], "counts": {N, S, V}, "early_beats",
               "couplets", "longest_run", "bigeminy", "trigeminy", "beats_in_noisy_parts", "median_beat_mv",
               "classifier": {name, version} | null},
     "rate": {"average_bpm", "min_bpm", "max_bpm"},          from beats outside noisy segments
     "irregularity": {"nrmssd", "turning_point_ratio", "verdict", "clean_rr", "method"},
     "noise": {"segments": [{"start_s", "end_s", "issues", "noise_ratio"}], "noisy_seconds", "verdict"},
     "explanation": {"applies", "reason" (plain words) | null, "rule", "source" (URL), "source_kind",
                     "rules_fired": [{id, strength: explains|may explain, finding, source, source_kind}],
                     "cannot_check", "summary", "limits_used"},
     "rhythm": the lead-presence-aware model reading lead I (first 10 s, as calibrated): status, rhythm statements
               (probability, call, threshold, lead-I test AUC), "leads": {"scenario": "lead1", "test_macro_auc": 0.847},
               "afib_by_10s_window",
     "display": {"fs": 125, "units": "mV", "filter": "0.5-40 Hz band-pass", "signal": [...]},
     "notes": [...] } ],
  "errors": [{"file": "export.zip/ecg_x.csv", "error": "..."}],
  "summary": {"strips", "needing_explanation", "explained", "files_with_errors"},
  "models": {"beats": {name, version} | null, "rhythm": {name, version, lead_i_test_macro_auc} | null},
  "intended_use": "..."
}
```

`422` when nothing could be read (`problems` lists each file), `413` over 25 MB, `429` over the rate limit. If the
beat or rhythm bundle cannot be loaded the strips are still read: beats are found but not classified (a note says
so), or the rhythm reading is `"unavailable"`.

How the reason is chosen, and each vendor's published limits with their sources: `ml/cardiosense_ml/watch/explain.py`.
The beat classifier and its AAMI test: `ml/cardiosense_ml/beats.py`, `beats_train.py`, FINDINGS.md.
