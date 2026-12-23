#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env

# Navigate to the data scripts directory
cd "$(dirname "$0")"

default_path DATA_HOME /path/to/data
# Points at the edge-feature subset used for the ablation; override for your own.
DATA_ROOT="${DATA_ROOT:-${DATA_HOME}/TCGA/BRCA/edge_updates_subset}"

python run_preprocessing.py \
    --input_path "${DATA_ROOT}/tiles" \
    --output_root "${DATA_ROOT}" \
    --clinical_data_path "${DATA_ROOT}" \
    --split_csv_path "${DATA_ROOT}/sample_split.csv" \
    --seg_path "${DATA_ROOT}/01_segmented_cells" \
    --feat_path "${DATA_ROOT}/02_features" \
    --graph_path "${DATA_ROOT}/03_graphs" \
    --edge_feat_path "${DATA_ROOT}/03b_edge_features" \
    --dataset_path "${DATA_ROOT}/04_dataset" \
    --steps 03b,04,05
