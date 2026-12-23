#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Recompute normalization statistics (step 05 only) with NaN-safe logic.

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env

cd "$(dirname "$0")"

default_path DATA_HOME /path/to/data
DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA}"

require_inputs "TCGA-BRCA renormalization" \
    "${DATA_ROOT}/tiles" \
    "${DATA_ROOT}/sample_split.csv" \
    "${DATA_ROOT}/tiles_new_features_224" || exit 1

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
    --steps 05
