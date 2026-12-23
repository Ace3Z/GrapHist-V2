#!/usr/bin/env bash
# Batch-effect analysis: does the encoder embed biology or the hospital that made
# the slide? LISI on TCGA-BRCA slide embeddings plus a permutation test.
#
#   bash experiments/run_batch_effects.sh
#   DRY_RUN=1 bash experiments/run_batch_effects.sh
#
# Both scripts read the same embeddings through BRCA_DATA_ROOT. Runtime is
# dominated by the permutation test; lower N_PERM for a quick check.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

banner "Batch effects: LISI site mixing + permutation test"
BUNDLE="${RESULTS_ROOT}/batch_effect"
need_dir BRCA_DATA_ROOT "${BUNDLE}/input_data/TCGA/BRCA" "TCGA-BRCA embeddings" || exit 1
export BRCA_DATA_ROOT

OUT="${OUT_ROOT}/batch_effects"
mkdir -p "${OUT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_env

STUDY="${REPO_ROOT}/studies/batch_effects"
PY="${PY:-python}"
N_PERM="${N_PERM:-1000}"

# Both entry points import batch_effect_analysis, so they run from the study dir.
cd "${STUDY}"

run "batch_effect_analysis" "${PY}" batch_effect_analysis.py --output-dir "${OUT}" || exit 1
run "permutation_lisi"      "${PY}" permutation_lisi.py --output-dir "${OUT}" --n-perm "${N_PERM}" || exit 1

echo
echo "DONE -> ${OUT}"
echo "  metrics.csv, permutation_results.csv, per_sample_lisi.csv, plots"
echo "Published numbers to compare against: ${BUNDLE}/results/"
