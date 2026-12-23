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

# ---------- Paths ----------
default_path DATA_HOME /path/to/data
DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"
default_path STUDENT_ROOT /path/to/workspace
SAVE_FOLDER="${STUDENT_ROOT}/checkpoints/gineconv_pretrain_dryrun"

# ---------- DRY RUN: 2 epochs, small batch ----------
# Same hyperparams as the real run, only max_epoch and batch_size differ.
# Verifies: data loading, model build, forward/backward, checkpointing, wandb logging.
require_inputs "pre-training dry run" \
    "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    "${DATA_ROOT}/sample_split.csv" \
    "${DATA_ROOT}/normalization.json" || exit 1

python pretrain.py \
    --activation prelu \
    --alpha_l 3 \
    --batch_size 64 \
    --batchnorm False \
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
    --max_epoch 2 \
    --node_pooling mean \
    --num_hidden 512 \
    --num_layers 5 \
    --num_workers 4 \
    --optimizer adam \
    --replace_rate 0.1 \
    --resume_run False \
    --run_name gineconv_pretrain_dryrun \
    --sample_data_folder "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    --sample_split_folder "${DATA_ROOT}" \
    --save_folder "${SAVE_FOLDER}" \
    --save_model True \
    --scale_vals_path "${DATA_ROOT}/normalization.json" \
    --scheduler False \
    --seed 0 \
    --train True \
    --weight_decay 0
