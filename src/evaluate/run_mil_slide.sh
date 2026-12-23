#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Usage: DATASET=BACH bash run_mil_slide.sh
# Valid datasets: BACH, BRACS, BreakHis, TCGA_BRCA
#
# Optional env vars:
#   CLASSIFIER  - attentive (default), additive, or conjunctive
#   ENCODER     - embedding namespace to read (defaults to MODEL, i.e. vicreg_full)

if [ -z "$DATASET" ]; then
    echo "ERROR: DATASET env var must be set (BACH, BRACS, BreakHis, or TCGA_BRCA)"
    exit 1
fi

# Normalize dataset name to match directory conventions
case "$(echo "$DATASET" | tr '[:upper:]' '[:lower:]')" in
    bach)      DATASET="BACH" ;;
    bracs)     DATASET="BRACS" ;;
    breakhis)  DATASET="BreakHis" ;;
    tcga_brca) DATASET="TCGA_BRCA" ;;
    *) echo "ERROR: Unknown dataset '$DATASET'"; exit 1 ;;
esac

CLASSIFIER="${CLASSIFIER:-attentive}"
EMB_NORM="${EMB_NORM:-none}"

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env

cd "$(dirname "$0")"

# ---------- Paths ----------
# TCGA_BRCA lives at a different path than the downstream datasets
default_path DATA_HOME /path/to/data
if [ "$DATASET" = "TCGA_BRCA" ]; then
    DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"
else
    DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/${DATASET}}"
fi
default_path STUDENT_ROOT /path/to/workspace

# This script reads embeddings someone else already generated, so the only thing
# it needs from the model selection is the namespace they were written under.
# ENCODER therefore tracks MODEL unless set explicitly; the embeddings for a
# given model live under the tag run_generate_embs.sh wrote them to.
ENCODER="${ENCODER:-${MODEL:-vicreg_full}}"
EMB_DIR="${STUDENT_ROOT}/embeddings/${ENCODER}/${DATASET}"

# These embeddings decide which model the published Table 2 numbers describe, and
# nothing downstream re-checks which encoder produced them. Missing directories
# must stop the run rather than let MIL train on the wrong tag or on nothing.
if [ ! -d "${EMB_DIR}/train" ] || [ ! -d "${EMB_DIR}/test" ]; then
    echo "[ERROR] no embeddings at ${EMB_DIR} (need train/ and test/)." >&2
    echo "        Generate them with src/train/run_generate_embs.sh, or set" >&2
    echo "        ENCODER to a tag that exists under ${STUDENT_ROOT}/embeddings/." >&2
    exit 1
fi
# Namespace results by emb_norm so sweeping none/l2/robust does not clobber
# each other's test_metrics.json, saved models, and loss-curve plots.
SAVE_DIR="${STUDENT_ROOT}/results/${ENCODER}/${DATASET}/${CLASSIFIER}/emb_${EMB_NORM}"
PROJECT_DIR="${STUDENT_ROOT}/wandb_mil"

echo "===== Slide-Level MIL Evaluation ====="
echo "  Dataset:    ${DATASET}"
echo "  Classifier: ${CLASSIFIER}"
echo "  Encoder:    ${ENCODER}"
echo "  Emb norm:   ${EMB_NORM}"
echo "  Train embs: ${EMB_DIR}/train"
echo "  Test embs:  ${EMB_DIR}/test"
echo "  Save dir:   ${SAVE_DIR}"
echo "======================================="

python main_slide.py \
    --dataset "${DATASET}" \
    --label_path "${DATA_ROOT}/sample_labels.csv" \
    --train_data_path "${EMB_DIR}/train" \
    --test_data_path "${EMB_DIR}/test" \
    --project_dir "${PROJECT_DIR}" \
    --save_dir "${SAVE_DIR}" \
    --classifier "${CLASSIFIER}" \
    --input_dim 512 \
    --seed 0 \
    --epochs 200 \
    --batch_size 64 \
    --n_splits 5 \
    --patience 15 \
    --delta 0.01 \
    --emb_norm "${EMB_NORM:-none}"
# Embedding normalization for the MIL inputs (track A for the gineconv
# magnitude blow-up): EMB_NORM=l2 or EMB_NORM=robust (default none).
