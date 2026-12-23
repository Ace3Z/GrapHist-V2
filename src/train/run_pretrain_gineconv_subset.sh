#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# ---------- Small-scale pretraining for PCA-collapse monitoring ----------
# Pretrains ACM-GINEConv on a SUBSAMPLE of TCGA-BRCA so you can watch the PCA
# explained-variance ratios (pca_1..pca_5) every epoch and kill bad configs
# early, instead of waiting days for a full run. Once a config looks promising
# here, launch the full run via run_pretrain_gineconv.sh.
#
# Tunable via env vars (defaults in parentheses):
#   SUBSAMPLE_FRAC  fraction of each split to keep        (0.02)
#   SUBSAMPLE_N     absolute graphs per split, 0=use frac (0)
#   STRATIFY_COL    label column to stratify subsample by (label)
#   PCA_EVERY       log PCA every N epochs                (1)
#   MAX_EPOCH       epochs                                (50)
#   BATCH_SIZE      batch size                            (512)
#   RUN_NAME        wandb run / checkpoint name           (gineconv_pretrain_subset)
#   MASK_RATE / REPLACE_RATE / LR / NUM_HIDDEN            (paper defaults)
#
# Example:
#   SUBSAMPLE_FRAC=0.05 PCA_EVERY=1 MAX_EPOCH=80 bash run_pretrain_gineconv_subset.sh

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env

cd "$(dirname "$0")"

# ---------- Paths ----------
default_path DATA_HOME /path/to/data
DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"
default_path STUDENT_ROOT /path/to/workspace
SAVE_FOLDER="${STUDENT_ROOT}/checkpoints/gineconv_pretrain_subset"

# ---------- Tunables ----------
SUBSAMPLE_FRAC="${SUBSAMPLE_FRAC:-0.02}"
SUBSAMPLE_N="${SUBSAMPLE_N:-0}"
STRATIFY_COL="${STRATIFY_COL:-label}"
PCA_EVERY="${PCA_EVERY:-1}"
MAX_EPOCH="${MAX_EPOCH:-50}"
BATCH_SIZE="${BATCH_SIZE:-512}"
RUN_NAME="${RUN_NAME:-gineconv_pretrain_subset}"
ENCODER_NORM="${ENCODER_NORM:-none}"
INPUT_NORM="${INPUT_NORM:-none}"
NORMALIZE_INPUT="${NORMALIZE_INPUT:-True}"
INPUT_MIN_STD="${INPUT_MIN_STD:-0.0}"
INPUT_CLIP="${INPUT_CLIP:-0.0}"
EDGE_DISTANCE_IN_PROJ="${EDGE_DISTANCE_IN_PROJ:-True}"
ENCODER_LAYERNORM="${ENCODER_LAYERNORM:-False}"
USE_VIRTUAL_NODE="${USE_VIRTUAL_NODE:-True}"
BATCHNORM="${BATCHNORM:-False}"
# Anti-collapse: VICReg-style variance/covariance regularizer on graph-pooled
# embeddings (0 = off) + effective-dim checkpoint selection (_bestdim_checkpoint.pt).
VICREG_VAR_WEIGHT="${VICREG_VAR_WEIGHT:-0.0}"
VICREG_COV_WEIGHT="${VICREG_COV_WEIGHT:-0.0}"
VICREG_GAMMA="${VICREG_GAMMA:-1.0}"
SAVE_BY_EFFDIM="${SAVE_BY_EFFDIM:-False}"
EFFDIM_WARMUP="${EFFDIM_WARMUP:-5}"
EFFDIM_LOSS_TOL="${EFFDIM_LOSS_TOL:-0.15}"
MASK_RATE="${MASK_RATE:-0.5}"
REPLACE_RATE="${REPLACE_RATE:-0.1}"
LR="${LR:-0.001}"
NUM_HIDDEN="${NUM_HIDDEN:-512}"

echo "===== Small-scale GINEConv pretraining (PCA monitor) ====="
echo "  Subsample frac: ${SUBSAMPLE_FRAC}   Subsample n: ${SUBSAMPLE_N}"
echo "  Stratify col:   ${STRATIFY_COL}"
echo "  PCA every:      ${PCA_EVERY} epoch(s)"
echo "  Max epoch:      ${MAX_EPOCH}   Batch size: ${BATCH_SIZE}"
echo "  Run name:       ${RUN_NAME}"
echo "  Encoder norm:   ${ENCODER_NORM}  (legacy LN flag: ${ENCODER_LAYERNORM})"
echo "  Input norm:     ${INPUT_NORM}"
echo "  Normalize input:${NORMALIZE_INPUT}  (min_std=${INPUT_MIN_STD} clip=${INPUT_CLIP})"
echo "  Dist in proj:   ${EDGE_DISTANCE_IN_PROJ}  (False = distance is edge weight only)"
echo "  Virtual node:   ${USE_VIRTUAL_NODE}"
echo "  BatchNorm:      ${BATCHNORM}"
echo "  VICReg:         var=${VICREG_VAR_WEIGHT} cov=${VICREG_COV_WEIGHT} gamma=${VICREG_GAMMA}"
echo "  Eff-dim ckpt:   ${SAVE_BY_EFFDIM}  (warmup=${EFFDIM_WARMUP} loss_tol=${EFFDIM_LOSS_TOL})"
echo "  Save folder:    ${SAVE_FOLDER}"
echo "=========================================================="

require_inputs "subset pre-training" \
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
    --encoder_layernorm "${ENCODER_LAYERNORM}" \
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
    --lr "${LR}" \
    --mask_rate "${MASK_RATE}" \
    --max_epoch "${MAX_EPOCH}" \
    --node_pooling mean \
    --num_hidden "${NUM_HIDDEN}" \
    --num_layers 5 \
    --num_workers 4 \
    --optimizer adam \
    --pca_every "${PCA_EVERY}" \
    --pca_max_batches 50 \
    --replace_rate "${REPLACE_RATE}" \
    --resume_run False \
    --run_name "${RUN_NAME}" \
    --sample_data_folder "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    --sample_split_folder "${DATA_ROOT}" \
    --save_folder "${SAVE_FOLDER}" \
    --save_model True \
    --scale_vals_path "${DATA_ROOT}/normalization.json" \
    --scheduler False \
    --seed 0 \
    --subsample_frac "${SUBSAMPLE_FRAC}" \
    --subsample_n "${SUBSAMPLE_N}" \
    --stratify_col "${STRATIFY_COL}" \
    --train True \
    --weight_decay 0 \
    --vicreg_var_weight "${VICREG_VAR_WEIGHT}" \
    --vicreg_cov_weight "${VICREG_COV_WEIGHT}" \
    --vicreg_gamma "${VICREG_GAMMA}" \
    --save_by_effdim "${SAVE_BY_EFFDIM}" \
    --effdim_warmup "${EFFDIM_WARMUP}" \
    --effdim_loss_tol "${EFFDIM_LOSS_TOL}"
