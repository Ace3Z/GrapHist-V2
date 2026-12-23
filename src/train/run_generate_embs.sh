#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Usage: DATASET=BACH bash run_generate_embs.sh
# Valid datasets: BACH, BRACS, BreakHis, TCGA_BRCA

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

# Checkpoint, embedding namespace and every load-critical architecture flag come
# from one selector, so they cannot drift apart. MODEL defaults to the released
# vicreg_full; see select_model in src/common/cluster_env.sh for the alternatives.
# Any individual value still wins if exported, e.g. CHECKPOINT=/my/own.pt.
#
# This script hardcodes `--scale slide` and whitelists 4 datasets. `--scale cell`
# exists in generate_embs.py, but it cannot rebuild the released cell-level sets
# from the NuCLS and PanNuke graphs that ship, which carry a 1-dim edge_attr, while
# this encoder slices edge_attr[:, 1:] into a Linear(74, 512). The published cell
# embeddings were written by generate_embs.py --scale cell with the released
# GrapHist++ encoder (virtual node removed); the v1 backbone in
# studies/adaptergnn/models_v1/ serves only the adapter study.
select_model || exit 1
OUTPUT_DIR="${STUDENT_ROOT}/embeddings/${EMB_TAG}/${DATASET}"
BATCHNORM="${BATCHNORM:-False}"

# Per-dataset normalization stats. Empirically, swapping to source-domain
# (TCGA-BRCA) stats hurt downstream MIL F1 on BACH (0.506 -> 0.427) even
# though it reduced absolute embedding magnitudes, because the encoder
# learned to expect inputs in the form (x - dataset_mean) / dataset_std
# during pretraining, and same-form per-dataset normalization at inference
# is what reproduces the baseline. Pathological slide outliers (BACH
# is096 |emb|~44k) are absorbed by attentive pooling and do not actually
# drag final F1.
SCALE_VALS_PATH="${DATA_ROOT}/normalization.json"

echo "===== Embedding Generation ====="
echo "  Dataset:    ${DATASET}"
echo "  Checkpoint: ${CHECKPOINT}"
echo "  Scale vals: ${SCALE_VALS_PATH}"
echo "  Output:     ${OUTPUT_DIR}"
echo "  Arch: encoder_norm=${ENCODER_NORM} input_norm=${INPUT_NORM} normalize_input=${NORMALIZE_INPUT}"
echo "        min_std=${INPUT_MIN_STD} clip=${INPUT_CLIP} dist_in_proj=${EDGE_DISTANCE_IN_PROJ} batchnorm=${BATCHNORM}"
echo "================================"

# generate_embeddings_slide() skips any patient whose output dir already
# exists, so stale runs would otherwise persist. Clear them up front.
# BUT: a probe run (PROBE_LAYERS>0) exits without writing embeddings, so
# never delete the existing embeddings in that case.
if [ "${PROBE_LAYERS:-0}" -gt 0 ]; then
    echo "PROBE_LAYERS=${PROBE_LAYERS}: diagnostics only, keeping ${OUTPUT_DIR}"
elif [ -d "${OUTPUT_DIR}" ]; then
    # Regenerating in place destroys whatever is already there, and the default
    # namespace is the one the released embeddings occupy. Refuse unless the
    # caller says so, rather than silently deleting a published artifact.
    if [ "${OVERWRITE:-0}" != "1" ]; then
        echo "[ERROR] ${OUTPUT_DIR} already exists and would be deleted." >&2
        echo "        Set EMB_TAG to a new namespace, or OVERWRITE=1 to replace it." >&2
        exit 1
    fi
    echo "Removing stale output dir: ${OUTPUT_DIR}"
    rm -rf "${OUTPUT_DIR}"
fi

# ---------- Generate slide-level embeddings ----------
# Model params must match pretraining config exactly.
python generate_embs.py \
    --dataset "${DATASET}" \
    --scale slide \
    --seed 0 \
    --checkpoint_path "${CHECKPOINT}" \
    --scale_vals_path "${SCALE_VALS_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --sample_data_folder "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    --sample_split_folder "${DATA_ROOT}" \
    --encoder acm_gineconv \
    --decoder acm_gineconv \
    --num_hidden 512 \
    --num_layers 5 \
    --mask_rate 0.5 \
    --replace_rate 0.1 \
    --alpha_l 3 \
    --activation prelu \
    --concat_hidden True \
    --batchnorm "${BATCHNORM}" \
    --encoder_norm "${ENCODER_NORM}" \
    --input_norm "${INPUT_NORM}" \
    --normalize_input "${NORMALIZE_INPUT}" \
    --input_min_std "${INPUT_MIN_STD}" \
    --input_clip "${INPUT_CLIP}" \
    --edge_distance_in_proj "${EDGE_DISTANCE_IN_PROJ}" \
    --batch_size 2048 \
    --num_workers 4 \
    --probe_layers "${PROBE_LAYERS:-0}"
# Diagnostics: PROBE_LAYERS=3 DATASET=BACH bash run_generate_embs.sh
# prints per-layer activation-norm stats and exits without writing embeddings.
