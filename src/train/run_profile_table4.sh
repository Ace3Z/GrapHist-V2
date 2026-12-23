#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Paper Table 4 inference profiling: peak GPU mem (GB) + mean ms/patch.
# Runs generate_embs.py --profile_inference, which times model.embed over a
# few batches then EXITS without writing embeddings.
#
# Look for the "INFERENCE EFFICIENCY (paper Table 4)" block in the output.
#
# Usage: DATASET=BACH bash run_profile_table4.sh
# Env (the checkpoint and its architecture default to the released
# `gineconv_vicreg_full`; set MODEL to profile a different one):
#   CHECKPOINT, PROFILE_BATCH_SIZES, ENCODER_NORM, INPUT_NORM, NORMALIZE_INPUT,
#   INPUT_MIN_STD, INPUT_CLIP, EDGE_DISTANCE_IN_PROJ
# VICReg has an identical inference profile (loss-only reg), so these numbers were
# published for both rows; override CHECKPOINT to re-confirm on the reg ckpt.

DATASET="${DATASET:-BACH}"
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

default_path STUDENT_ROOT /path/to/workspace
default_path DATA_HOME /path/to/data
if [ "$DATASET" = "TCGA_BRCA" ]; then
    DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"
else
    DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/${DATASET}}"
fi

# Checkpoint and the architecture it needs come from one selector; see
# select_model in src/common/cluster_env.sh. Defaults to the released
# vicreg_full.
#
# Both published Table 4 rows report the same figures, because VICReg is
# loss-only: it changes the objective, not the graph, so the two checkpoints
# share a parameter count and an inference profile. Either therefore reproduces
# the published row. Use MODEL=ln_minstd_distw to measure the exact checkpoint
# the original numbers were taken on.
select_model || exit 1
# Paper setup: BACH, batch size 48, H200. Sweep multiple with e.g. "1 48 256".
PROFILE_BATCH_SIZES="${PROFILE_BATCH_SIZES:-48}"

echo "===== Table 4 Inference Profiling ====="
echo "  Dataset:      ${DATASET}"
echo "  Checkpoint:   ${CHECKPOINT}"
echo "  Batch sizes:  ${PROFILE_BATCH_SIZES}"
echo "  Arch: encoder_norm=${ENCODER_NORM} input_norm=${INPUT_NORM} normalize_input=${NORMALIZE_INPUT}"
echo "        min_std=${INPUT_MIN_STD} clip=${INPUT_CLIP} dist_in_proj=${EDGE_DISTANCE_IN_PROJ}"
echo "======================================="

require_inputs "profiling" \
    "${CHECKPOINT}" \
    "${DATA_ROOT}/normalization.json" \
    "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" || exit 1

python generate_embs.py \
    --dataset "${DATASET}" \
    --scale slide \
    --seed 0 \
    --profile_inference True \
    --profile_batch_sizes "${PROFILE_BATCH_SIZES}" \
    --checkpoint_path "${CHECKPOINT}" \
    --scale_vals_path "${DATA_ROOT}/normalization.json" \
    --output_dir /tmp/profile_dummy \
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
    --encoder_norm "${ENCODER_NORM}" \
    --input_norm "${INPUT_NORM}" \
    --normalize_input "${NORMALIZE_INPUT}" \
    --input_min_std "${INPUT_MIN_STD}" \
    --input_clip "${INPUT_CLIP}" \
    --edge_distance_in_proj "${EDGE_DISTANCE_IN_PROJ}" \
    --num_workers 4
