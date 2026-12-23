#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env

# Navigate to the training scripts directory
cd "$(dirname "$0")"

# ---------- Tunables (defaults reproduce the original baseline) ----------
RUN_NAME="${RUN_NAME:-gineconv_pretrain}"
MAX_EPOCH="${MAX_EPOCH:-100}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
# PCA-collapse logging cadence. Cheap (val loop already runs every epoch), so
# a small value gives a fine collapse trajectory at ~no cost. Default 10 keeps
# the historical behavior.
PCA_EVERY="${PCA_EVERY:-10}"
PCA_MAX_BATCHES="${PCA_MAX_BATCHES:-50}"
# Architecture / normalization knobs (validated on the f0.10 subset proxy):
ENCODER_NORM="${ENCODER_NORM:-none}"            # none | layer | graph
INPUT_NORM="${INPUT_NORM:-none}"                # none | batch | layer (learnable stem)
NORMALIZE_INPUT="${NORMALIZE_INPUT:-True}"      # static json standardization on/off
INPUT_MIN_STD="${INPUT_MIN_STD:-0.0}"           # floor tiny stds (0 = off)
INPUT_CLIP="${INPUT_CLIP:-0.0}"                 # clamp standardized values (0 = off)
EDGE_DISTANCE_IN_PROJ="${EDGE_DISTANCE_IN_PROJ:-True}"  # False = distance as edge weight only
USE_VIRTUAL_NODE="${USE_VIRTUAL_NODE:-True}"
BATCHNORM="${BATCHNORM:-False}"
# Anti-collapse: VICReg-style var/cov regularizer on graph-pooled embeddings
# (0 = off) + effective-dim checkpoint selection (_bestdim_checkpoint.pt).
VICREG_VAR_WEIGHT="${VICREG_VAR_WEIGHT:-0.0}"
VICREG_COV_WEIGHT="${VICREG_COV_WEIGHT:-0.0}"
VICREG_GAMMA="${VICREG_GAMMA:-1.0}"
SAVE_BY_EFFDIM="${SAVE_BY_EFFDIM:-False}"
EFFDIM_WARMUP="${EFFDIM_WARMUP:-5}"
EFFDIM_LOSS_TOL="${EFFDIM_LOSS_TOL:-0.15}"

# ---------- Paths ----------
default_path DATA_HOME /path/to/data
DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"
# Namespace the checkpoint dir by RUN_NAME so distinct configs don't overwrite
# each other (checkpoint file is <run_name>_checkpoint.pt inside it). Default
# RUN_NAME reproduces the original checkpoints/gineconv_pretrain/ path.
default_path STUDENT_ROOT /path/to/workspace
SAVE_FOLDER="${STUDENT_ROOT}/checkpoints/${RUN_NAME}"

echo "===== Full GINEConv pretraining ====="
echo "  Run name:       ${RUN_NAME}"
echo "  Max epoch:      ${MAX_EPOCH}   Batch size: ${BATCH_SIZE}"
echo "  PCA every:      ${PCA_EVERY} epoch(s)   (max ${PCA_MAX_BATCHES} val batches)"
echo "  Encoder norm:   ${ENCODER_NORM}   Input norm: ${INPUT_NORM}   BatchNorm: ${BATCHNORM}"
echo "  Normalize input:${NORMALIZE_INPUT}  (min_std=${INPUT_MIN_STD} clip=${INPUT_CLIP})"
echo "  Dist in proj:   ${EDGE_DISTANCE_IN_PROJ}   Virtual node: ${USE_VIRTUAL_NODE}"
echo "  Save folder:    ${SAVE_FOLDER}"
echo "====================================="

# ---------- Pretraining with ACM-GINEConv ----------
# Hyperparams match GrapHist paper (Section 4.2.1, Figure 4a best config)
# except encoder/decoder switched to acm_gineconv.
#
# Paper reference (MedIA VSI):
#   - Embedding dim 512, mask_rate 0.5, replace_rate 0.1  (Fig 4a best)
#   - Encoder depth 5, decoder depth 1 (hardcoded in edcoder.py)
#   - Batch size 2048, 100 epochs, Adam lr=0.001, no weight decay
#   - Loss: SCE with alpha_l=3
#   - Concat hidden (jumping knowledge): True
#   - Activation: PReLU
#   - No batch norm, no scheduler
require_inputs "pre-training" \
    "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    "${DATA_ROOT}/sample_split.csv" \
    "${DATA_ROOT}/normalization.json" || exit 1

python pretrain.py \
    --activation prelu \
    --alpha_l 3 \
    --batch_size "${BATCH_SIZE}" \
    --batchnorm "${BATCHNORM}" \
    --encoder_norm "${ENCODER_NORM}" \
    --input_norm "${INPUT_NORM}" \
    --normalize_input "${NORMALIZE_INPUT}" \
    --input_min_std "${INPUT_MIN_STD}" \
    --input_clip "${INPUT_CLIP}" \
    --edge_distance_in_proj "${EDGE_DISTANCE_IN_PROJ}" \
    --use_virtual_node "${USE_VIRTUAL_NODE}" \
    --concat_hidden True \
    --dataset TCGA_BRCA \
    --decoder acm_gineconv \
    --drop_edge_rate 0.0 \
    --dropout 0.2 \
    --encoder acm_gineconv \
    --load_model False \
    --logging True \
    --loss_fn sce \
    --lr 0.001 \
    --mask_rate 0.5 \
    --max_epoch "${MAX_EPOCH}" \
    --node_pooling mean \
    --num_hidden 512 \
    --num_layers 5 \
    --num_workers 4 \
    --optimizer adam \
    --pca_every "${PCA_EVERY}" \
    --pca_max_batches "${PCA_MAX_BATCHES}" \
    --replace_rate 0.1 \
    --resume_run False \
    --run_name "${RUN_NAME}" \
    --sample_data_folder "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    --sample_split_folder "${DATA_ROOT}" \
    --save_folder "${SAVE_FOLDER}" \
    --save_model True \
    --scale_vals_path "${DATA_ROOT}/normalization.json" \
    --scheduler False \
    --seed 0 \
    --train True \
    --weight_decay 0 \
    --vicreg_var_weight "${VICREG_VAR_WEIGHT}" \
    --vicreg_cov_weight "${VICREG_COV_WEIGHT}" \
    --vicreg_gamma "${VICREG_GAMMA}" \
    --save_by_effdim "${SAVE_BY_EFFDIM}" \
    --effdim_warmup "${EFFDIM_WARMUP}" \
    --effdim_loss_tol "${EFFDIM_LOSS_TOL}"
