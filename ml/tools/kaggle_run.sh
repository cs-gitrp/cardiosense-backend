#!/usr/bin/env bash
# Usage: ml/tools/kaggle_run.sh <job-name> <job-script> <data-dataset> [gpu]
# Bundles ml/ (+ legacy model) as a private Kaggle dataset version, runs the job, pulls results.
set -euo pipefail
JOB=$1; SCRIPT=$2; DATA=$3; GPU=${4:-false}
K=${KAGGLE:-/g/chandan/.tools/trainenv/Scripts/kaggle.exe}
OWNER=${KAGGLE_OWNER:-chandan294}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${CS_KAGGLE_WORK:-/g/chandan/.tools/kaggle/cardiosense}
SRC=$WORK/cardiosense-ml-src
rm -rf "$SRC"; mkdir -p "$SRC/ml" "$SRC/ml_artifacts/cardiosense_pipeline"
cp -r "$REPO/ml/cardiosense_ml" "$REPO/ml/registry" "$REPO/ml/pyproject.toml" "$SRC/ml/"
git -C "$REPO" rev-parse --short HEAD > "$SRC/ml/cardiosense_ml/BUILD"
find "$SRC" -name __pycache__ -prune -exec rm -rf {} +
cp "$REPO/ml_artifacts/cardiosense_pipeline/ecg_model.keras" "$SRC/ml_artifacts/cardiosense_pipeline/"
printf '{"title":"cardiosense-ml-src","id":"%s/cardiosense-ml-src","licenses":[{"name":"other"}]}' "$OWNER" > "$SRC/dataset-metadata.json"
if "$K" datasets status "$OWNER/cardiosense-ml-src" >/dev/null 2>&1; then
  "$K" datasets version -p "$SRC" -m "$(git -C "$REPO" rev-parse --short HEAD)" -r zip -q
else
  "$K" datasets create -p "$SRC" -r zip -q
fi
JD=$WORK/$JOB; rm -rf "$JD"; mkdir -p "$JD"; cp "$SCRIPT" "$JD/job.py"
printf '{"id":"%s/%s","title":"%s","code_file":"job.py","language":"python","kernel_type":"script","is_private":true,"enable_gpu":%s,"enable_internet":false,"dataset_sources":["%s/cardiosense-ml-src","%s"],"competition_sources":[],"kernel_sources":[]}' \
  "$OWNER" "$JOB" "$JOB" "$GPU" "$OWNER" "$DATA" > "$JD/kernel-metadata.json"
echo "bundle uploaded; waiting for it to be ready"; for i in $(seq 1 60); do "$K" datasets status "$OWNER/cardiosense-ml-src" 2>/dev/null | grep -qi ready && break; sleep 10; done
"$K" kernels push -p "$JD"
echo "pushed $OWNER/$JOB"
