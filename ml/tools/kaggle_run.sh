#!/usr/bin/env bash
# Usage: ml/tools/kaggle_run.sh <job-name> <job-script> <datasets,comma,separated> [gpu] [kernel-sources,comma] [internet]
#   gpu: false (CPU), true (GPU, accelerator $ACCEL, default NvidiaTeslaT4) or tpu (TPU v5e-8)
# Bundles ml/ (+ legacy model) as a private Kaggle dataset version, runs the job, pulls results.
set -euo pipefail
JOB=$1; SCRIPT=$2; DATA=$3; GPU=${4:-false}; KSRC=${5:-}; NET=${6:-false}
json_list() { local out=""; IFS=',' read -ra a <<< "$1"; for x in "${a[@]}"; do [ -n "$x" ] && out="$out\"$x\","; done; echo "[${out%,}]"; }
K=${KAGGLE:-/e/chandan/.tools/trainenv/Scripts/kaggle.exe}
OWNER=${KAGGLE_OWNER:-chandan294}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${CS_KAGGLE_WORK:-/e/chandan/.tools/kaggle/cardiosense}
BUNDLE=${CS_BUNDLE:-cardiosense-ml-src}  # separate bundles keep GPU jobs independent of frequent CPU pushes
SRC=$WORK/$BUNDLE
rm -rf "$SRC"; mkdir -p "$SRC/ml" "$SRC/ml_artifacts/cardiosense_pipeline"
cp -r "$REPO/ml/cardiosense_ml" "$REPO/ml/registry" "$REPO/ml/pyproject.toml" "$SRC/ml/"
rm -rf "$SRC/ml/registry"/ptbxl71-*  # the served bundles are large: they travel as the cardiosense-bundles dataset
git -C "$REPO" rev-parse --short HEAD > "$SRC/ml/cardiosense_ml/BUILD"
find "$SRC" -name __pycache__ -prune -exec rm -rf {} +
cp "$REPO/ml_artifacts/cardiosense_pipeline/ecg_model.keras" "$SRC/ml_artifacts/cardiosense_pipeline/"
printf '{"title":"%s","id":"%s/%s","licenses":[{"name":"other"}]}' "$BUNDLE" "$OWNER" "$BUNDLE" > "$SRC/dataset-metadata.json"
# CS_SKIP_BUNDLE=1: a second job from the SAME commit reuses the bundle already uploaded instead of sending
# ~200 MB again. Safe: the BUILD check below still refuses to run if what Kaggle serves is not this commit.
if [ "${CS_SKIP_BUNDLE:-}" = "1" ]; then
  echo "reusing the bundle already on Kaggle (CS_SKIP_BUNDLE=1); the BUILD check below verifies the commit"
elif "$K" datasets status "$OWNER/$BUNDLE" >/dev/null 2>&1; then
  "$K" datasets version -p "$SRC" -m "$(git -C "$REPO" rev-parse --short HEAD)" -r zip -q
else
  "$K" datasets create -p "$SRC" -r zip -q
fi
JD=$WORK/$JOB; rm -rf "$JD"; mkdir -p "$JD"; cp "$SCRIPT" "$JD/job.py"
# every job runs as a notebook (Chandan, 12 Dec 2026): code, outputs and plots visible cell by cell on kaggle.com
PY=${CS_PY:-/e/chandan/.tools/cardiosense-audit/venv/Scripts/python.exe}
"$PY" "$REPO/ml/tools/script_to_notebook.py" "$JD/job.py" "$JD/job.ipynb" || { echo "notebook conversion failed" >&2; exit 1; }
case "$GPU" in true) EG=true; ET=false ;; tpu) EG=false; ET=true ;; false) EG=false; ET=false ;;
  *) echo "gpu must be true, false or tpu (got $GPU)" >&2; exit 1 ;; esac
printf '{"id":"%s/%s","title":"%s","code_file":"job.ipynb","language":"python","kernel_type":"notebook","is_private":true,"enable_gpu":%s,"enable_tpu":%s,"enable_internet":%s,"dataset_sources":%s,"competition_sources":[],"kernel_sources":%s}' \
  "$OWNER" "$JOB" "$JOB" "$EG" "$ET" "$NET" "$(json_list "$OWNER/$BUNDLE,$DATA")" "$(json_list "$KSRC")" > "$JD/kernel-metadata.json"
# Wait until the NEW version is the one Kaggle serves, by reading back the commit written into ml/cardiosense_ml/BUILD.
# `datasets status` is about the dataset, not the pending version: it says "ready" while the old version is still what a
# kernel would get, and a kernel pins its inputs when it launches. On 22 Dec 2026 that ran a job against a bundle 100+
# commits old; it failed loudly only because the module it needed did not exist yet. Stale code must never run silently.
WANT=$(git -C "$REPO" rev-parse --short HEAD)
VD=$(mktemp -d); trap 'rm -rf "$VD"' EXIT
echo "bundle uploaded; waiting for Kaggle to serve $WANT"
GOT=
for i in $(seq 1 90); do
  rm -rf "${VD:?}"/*
  if "$K" datasets download "$OWNER/$BUNDLE" -f ml/cardiosense_ml/BUILD -p "$VD" >/dev/null 2>&1; then
    GOT=$(find "$VD" -name BUILD -exec cat {} \; 2>/dev/null | tr -d '[:space:]')
    [ "$GOT" = "$WANT" ] && { echo "bundle is serving $WANT after $((i * 10))s"; break; }
  fi
  sleep 10
done
if [ "$GOT" != "$WANT" ]; then
  echo "Kaggle is still serving ${GOT:-no BUILD} for $OWNER/$BUNDLE, not $WANT: refusing to run stale code" >&2
  exit 1
fi
ACC=()
[ "$GPU" = "true" ] && ACC=(--accelerator "${ACCEL:-NvidiaTeslaT4}")  # the default maps to the retired P100 queue
[ "$GPU" = "tpu" ] && ACC=(--accelerator TpuV5E8)
# Kaggle allows 2 GPU and 5 CPU batch sessions at a time: wait for a free slot instead of failing (up to WAIT_MIN minutes)
for attempt in $(seq 1 $(( ${WAIT_MIN:-360} / 5 ))); do
  OUT=$("$K" kernels push -p "$JD" "${ACC[@]}" 2>&1)
  echo "$OUT" | grep -v -i "warning" | tail -2
  if echo "$OUT" | grep -qi "successfully pushed"; then echo "pushed $OWNER/$JOB"; exit 0; fi
  if echo "$OUT" | grep -qiE "Maximum batch (GPU|CPU|TPU) session"; then echo "session slots full; retrying in 5 min"; sleep 300; continue; fi
  echo "push FAILED for $OWNER/$JOB" >&2; exit 1
done
echo "push gave up after waiting for a session slot: $OWNER/$JOB" >&2; exit 1
