#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Usage: bash run_preprocessing_TCGA_BRCA_shard_04.sh <shard_index> <num_shards>
# Example: bash run_preprocessing_TCGA_BRCA_shard_04.sh 0 64

SHARD_INDEX=${1:?Usage: $0 <shard_index> <num_shards>}
NUM_SHARDS=${2:?Usage: $0 <shard_index> <num_shards>}

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env

cd "$(dirname "$0")"

default_path DATA_HOME /path/to/data
DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"

python run_preprocessing.py \
    --input_path "${DATA_ROOT}/tiles" \
    --output_root "${DATA_ROOT}" \
    --clinical_data_path "${DATA_ROOT}" \
    --split_csv_path "${DATA_ROOT}/sample_split.csv" \
    --seg_path "${DATA_ROOT}/tiles_nuclei_224" \
    --feat_path "${DATA_ROOT}/tiles_new_features_224" \
    --graph_path "${DATA_ROOT}/tiles_new_graphs_224" \
    --edge_feat_path "${DATA_ROOT}/tiles_new_edge_features_224" \
    --dataset_path "${DATA_ROOT}/tiles_new_graph_dataset_with_edge_features_224" \
    --steps 04 \
    --shard_index "${SHARD_INDEX}" \
    --num_shards "${NUM_SHARDS}"
