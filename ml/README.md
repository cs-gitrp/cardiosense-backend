# CardioSense ML

Everything that trains, evaluates and exports the CardioSense models. Every number the site, the README or a paper
shows comes from a results file written here (`results/*.json`), never typed by hand.

## Layout

| Path | What |
| --- | --- |
| `cardiosense_ml/data/` | Dataset readers. `ptbxl.py`: PTB-XL metadata, the six benchmark label tasks, official folds (train 1-8, val 9, test 10), the legacy split, signal loading |
| `cardiosense_ml/metrics.py` | AUC, macro AUC, calibration error, Brier, sensitivity/specificity, bootstrap confidence intervals |
| `cardiosense_ml/models/` | Model wrappers. `legacy.py`: the original 3-block CNN + Platt scaling, loaded without the old pickle |
| `cardiosense_ml/results.py` | Writes one JSON per result with data version, split, size and code commit |
| `registry/` | One folder per model: calibration, input contract, source |
| `kaggle/` | Job scripts that run on Kaggle's free machines |
| `tools/kaggle_run.sh` | Bundles the code, starts a Kaggle job |
| `tests/` | Fast tests with synthetic data (no TensorFlow, no downloads) |

## Commands

```bash
pip install -e ".[test]"        # add [tf] to run models locally
pytest -q
python -m cardiosense_ml describe --data <ptb-xl folder>
python -m cardiosense_ml reproduce-legacy --data <ptb-xl 1.0.1 folder> --out results
bash tools/kaggle_run.sh cardiosense-reproduce-legacy kaggle/job_reproduce_legacy.py khyeh0719/ptb-xl-dataset
```

## Rules

- Test sets are touched once per final number. Model choice uses the validation fold only.
- Every metric is reported with a 95% bootstrap interval and the number of records.
- Credentialed data (MIMIC-IV, EchoNext) never leaves the PC and never appears in public output.
