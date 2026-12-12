# Running CardioSense ML jobs on Kaggle

Training and evaluation run on Kaggle's free machines, not on the PC. Each job is a small script here plus:

1. **Code bundle**: `tools/bundle.sh` copies `ml/` (and the model files a job needs, at the same relative paths)
   into a private Kaggle dataset, `chandan294/cardiosense-ml-src`, as a new version.
2. **Job**: a private script kernel with `kernel-metadata.json` listing the code bundle and the data
   (for example `khyeh0719/ptb-xl-dataset` for PTB-XL 1.0.1).
3. **Results**: `kaggle kernels output` pulls `results/*.json` back into `ml/results/`.

Data stays on Kaggle; nothing large is downloaded. Credentialed data (MIMIC-IV, EchoNext) never goes to Kaggle.
