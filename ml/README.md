# CardioSense ML

Everything that trains, evaluates, exports and serves the CardioSense models. Every number the site, the README or a
paper shows comes from a results file written here (`results/*.json`), never typed by hand. Findings worth keeping
for the papers are in `FINDINGS.md` (newest first).

## Layout

| Path | What |
| --- | --- |
| `cardiosense_ml/data/` | Dataset readers: PTB-XL (tasks, official folds: train 1-8, val 9, test 10), the CinC 2020/2021 sets with SNOMED mapping, a WFDB reader, cache preparation |
| `cardiosense_ml/io/` | The input layer: any upload (WFDB, CSV, JSON, NPY, EDF, GE MUSE / Philips / HL7 aECG XML, DICOM, Apple Watch, zip) to one clean `ECG` in mV, with every assumption recorded; resampling (partly recorded leads stretch by stretch); the model window |
| `cardiosense_ml/nn/`, `train.py`, `runner.py` | Networks (xresnet1d101, inception1d, resnet1d_wang, ECGFounder), training with divergence guards, multi-GPU plans |
| `cardiosense_ml/masks.py` | Lead-presence-aware ("masked") models: printout, limb-only, single-lead and random masks |
| `cardiosense_ml/evaluate.py`, `external.py`, `metrics.py`, `plots.py` | Ensembles, calibration chosen on fold 9, bootstrap CIs, subgroups, missing-lead scenarios, external hospitals, figures |
| `cardiosense_ml/infer.py`, `export.py` | Prediction exactly as evaluated; ONNX export with the whole path in the graph and a parity check |
| `cardiosense_ml/diagnose.py` | Served model bundles (ONNX + cut-offs + conformal fits + test numbers + limitations) and the `Diagnoser`/`Registry` the API uses; declines what it can't read |
| `cardiosense_ml/conformal.py` | "Can't tell" with a guarantee: class-conditional conformal calls per statement |
| `cardiosense_ml/measure.py`, `measure_eval.py` | Intervals and axis from a 12-lead median beat (validated against GE 12SL), plausibility flags, the quality gate |
| `cardiosense_ml/quality_eval.py`, `quality_calibrate.py` | How the quality gate behaves on clean and damaged records, and whether it agrees with real model harm |
| `cardiosense_ml/reversal.py`, `reversal_eval.py` | Limb-electrode swap checks and their PTB-XL validation |
| `cardiosense_ml/clinical/` | Clinical Risk Lab (UCI heart disease, hospital-held-out evaluation, the shipped points score) |
| `cardiosense_ml/vision/` | Paper-ECG image work (in progress) |
| `cardiosense_ml/evidence/` | Evidence rooms: served readings and ECGFounder embeddings of PTB-XL (`extract.py`, on Kaggle), results by sex and age band (`subgroups.py`), the failure gallery (`failures.py`), the model's map and familiarity (`mapping.py`); `build.py` writes `results/evidence/` |
| `cardiosense_ml/models/legacy.py` | The original 3-block CNN, reproduced |
| `registry/` | Served model bundles and the legacy model's calibration |
| `samples/` | Demo ECGs from PTB-XL fold 10 (CC BY 4.0) |
| `results/` | Result JSONs and figures; `results/clinical/` holds the clinical model |
| `registry/camera-coach-v1/` | the camera coach the BROWSER downloads: `coach.onnx` (float, 8.3 MB - the int8 file failed its agreement rule), `bundle.json` with the thresholds and `layout_ships: false`, and `fixtures/` so a browser can check its own answer. Served by the website as a static file, never by the API; `tests/test_coach_bundle.py` checks the hash and that the card does not claim what the study refused |
| `kaggle/` | Job scripts for Kaggle's free machines; `tools/kaggle_run.sh` bundles the code and starts one (CPU, GPU or TPU) |
| `tests/` | Fast tests with synthetic data and the demo ECGs (no downloads) |

## Commands

```bash
pip install -e ".[test]"                    # plus torch, onnx, onnxruntime, neurokit2 for the full suite
pytest -q
python -m cardiosense_ml describe --data <ptb-xl folder>
python -m cardiosense_ml make-bundle --runs <run dirs> --out registry/<name> --name <name> --version <v> \
    --parity samples --statements <ptb-xl>/scp_statements.csv --limitation "..."
python -m cardiosense_ml conformal-report --runs <run dirs> --out results/<where>
python -m cardiosense_ml.evidence.build --meta <ptb-xl metadata> --extract <job_evidence output>   # subgroups + failures
CS_BUNDLE=cardiosense-ml-cpu bash tools/kaggle_run.sh <job-name> kaggle/<job>.py <datasets> [false|true|tpu] [kernel sources] [internet]
```

## Rules

- Test sets are touched once per final number. Every choice (epoch, calibration, cut-off, conformal fit, rule
  threshold) uses validation folds only.
- Every metric is reported with a 95% bootstrap interval and the number of records.
- Credentialed data (MIMIC-IV, EchoNext) never leaves the PC and never appears in public output.
- Each new piece gets an independent review before it counts as done.
