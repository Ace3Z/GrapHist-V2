#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Preprocess a SPIDER organ into GrapHist graphs with 75-dim edge features.
# The input tree + label/split CSVs must already exist (built by
# make_spider_patch_input.py). Runs run_preprocessing.py steps 01->05 using the
# default output layout under $WORK (01_segmented_cells, 02_features, 03_graphs,
# 03b_edge_features, 04_dataset, normalization.json) -- the same paths the status
# check and the embedding step expect.
#
# Written for a single GPU job on a cluster; it runs unchanged on a local machine,
# but also works interactively.
#
# Usage (inside job): ORGAN=breast STEPS=01,02,03,03b,04,05 bash run_preprocessing_SPIDER.sh
# Env vars:
#   ORGAN          - organ subdir under $STUD/spider (default: breast)
#   WORK           - working root (default: $STUD/spider/$ORGAN); set to a *_smoke
#                    dir to preprocess a smoke subset
#   STEPS          - comma-separated step IDs (default: 01,02,03,03b,04,05)
#   SHARD_INDEX    - shard index for steps 03b/04 (default: 0)
#   NUM_SHARDS     - number of shards for steps 03b/04 (default: 1)
#   DIST_THRESHOLD - max edge distance in microns (default: 100)
#   NUM_GPUS       - GPUs for steps 02/03b (default: 0 = auto-detect all in job)

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env
cd "$(dirname "$0")"

default_path STUDENT_ROOT /path/to/workspace
STUD="${STUDENT_ROOT}"
ORGAN="${ORGAN:-breast}"
WORK="${WORK:-$STUD/spider/$ORGAN}"
# Raw SPIDER download (HistAI layout: SPIDER-<organ>/SPIDER-<organ>/{metadata.json,images})
default_path DATA_HOME /path/to/data
RAW="${RAW:-${DATA_HOME}/SPIDER-${ORGAN}/SPIDER-${ORGAN}}"
STEPS="${STEPS:-01,02,03,03b,04,05}"
SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
DIST_THRESHOLD="${DIST_THRESHOLD:-100}"
NUM_GPUS="${NUM_GPUS:-0}"

echo "===== SPIDER preprocessing ====="
echo "  Organ:   ${ORGAN}"
echo "  Work:    ${WORK}"
echo "  Raw:     ${RAW}"
echo "  Steps:   ${STEPS}"
echo "  Shard:   ${SHARD_INDEX} / ${NUM_SHARDS}"
echo "  DistThr: ${DIST_THRESHOLD}  NumGPUs: ${NUM_GPUS}"
echo "================================"

# STEP 1 (self-contained): build the input tree + label/split CSVs if absent.
# CPU only + idempotent (symlinks skip if present), so it is safe to keep here.
if [ ! -d "${WORK}/input" ]; then
    echo "--- ${WORK}/input missing: building input tree from ${RAW} ---"
    if [ ! -f "${RAW}/metadata.json" ]; then
        echo "ERROR: ${RAW}/metadata.json not found -- is SPIDER-${ORGAN} downloaded?"
        exit 1
    fi
    python make_spider_patch_input.py \
        --metadata_json "${RAW}/metadata.json" \
        --images_dir    "${RAW}/images" \
        --out_input_dir "${WORK}/input" \
        --out_csv_dir   "${WORK}"
fi

python run_preprocessing.py \
    --input_path         "${WORK}/input" \
    --output_root        "${WORK}" \
    --clinical_data_path "${WORK}" \
    --split_csv_path     "${WORK}/sample_split.csv" \
    --dist_threshold     "${DIST_THRESHOLD}" \
    --num_gpus           "${NUM_GPUS}" \
    --steps              "${STEPS}" \
    --shard_index        "${SHARD_INDEX}" \
    --num_shards         "${NUM_SHARDS}"
