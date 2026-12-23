#!/usr/bin/env bash
# Parameter-efficient fine-tuning of the v1 encoder (cell-type identification). Its
# message-passing weights stay frozen; the adapters, all biases, the jumping-knowledge
# projection and the classifier train.
#
#   bash experiments/run_adaptergnn.sh                 # both protocols
#   PROTOCOL=shared bash experiments/run_adaptergnn.sh # one of: shared | optuna | both
#   DRY_RUN=1 bash experiments/run_adaptergnn.sh       # resolve inputs, run nothing
#
# The shared protocol uses one recipe across all six columns and follows the fold
# scheme and unweighted loss of the supervised baselines, though not their learning
# rate or grid. Optuna protocol is the
# method's best effort: class-weighted CE with per-task tuned hyperparameters.
# The search was unseeded, so those values are replayed here rather than re-tuned
# (for NuCLS super they are the values of a single fold-1 run).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

banner "AdapterGNN: parameter-efficient fine-tuning"
BUNDLE="${RESULTS_ROOT}/adaptergnn"
need_dir ADAPTER_DATA "${BUNDLE}/input_data"                             "AdapterGNN input data" || exit 1
need_dir ADAPTER_CKPT "${ADAPTER_DATA}/checkpoints/graphist/graphist.pt" "v1 checkpoint"         || exit 1
need_dir PANUKE_ROOT  "${ADAPTER_DATA}/panuke/processed"                 "PanNuke processed"     || exit 1
need_dir NUCLS_ROOT   "${ADAPTER_DATA}/NuCLS/processed"                  "NuCLS processed"       || exit 1

OUT="${OUT_ROOT}/adaptergnn"
mkdir -p "${OUT}"
PROTOCOL="${PROTOCOL:-both}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_env

SHARED_RUNNER="${REPO_ROOT}/studies/adaptergnn/mil_code/main_adaptergnn_with_cv_cell.py"
FINETUNE="${REPO_ROOT}/studies/adaptergnn/finetune_cell.py"
SPLITS="${NUCLS_ROOT}/train_test_splits"
PY="${PY:-python}"

# ---------------------------------------------------------------- Shared
# Every flag not passed here is the runner's own default, which is what defines
# the protocol: lr 1e-5, batch 64, 250 epochs, patience 15, unweighted CE, seed 0.
shared_one() {
    local name="$1"; shift
    run "shared/${name}" "${PY}" "${SHARED_RUNNER}" "$@" \
        --feature_set new \
        --pretrained_checkpoint "${ADAPTER_CKPT}" \
        --save_dir "${OUT}/shared/${name}" || exit 1
}

if [ "${PROTOCOL}" = "shared" ] || [ "${PROTOCOL}" = "both" ]; then
    shared_one p20_breast    --dataset panuke_20x  --organ breast --data_root "${PANUKE_ROOT}"
    shared_one p20_pancancer --dataset panuke_20x  --organ all    --data_root "${PANUKE_ROOT}"
    shared_one p40_breast    --dataset panuke_40x  --organ breast --data_root "${PANUKE_ROOT}"
    shared_one p40_pancancer --dataset panuke_40x  --organ all    --data_root "${PANUKE_ROOT}"
    shared_one nucls_main    --dataset NuCLS_main  --data_root "${NUCLS_ROOT}" --fold_dir "${SPLITS}"
    shared_one nucls_super   --dataset NuCLS_super --data_root "${NUCLS_ROOT}" --fold_dir "${SPLITS}"
fi

# ---------------------------------------------------------------- Optuna
COMMON=(--pretrained_checkpoint "${ADAPTER_CKPT}" --num_hidden 512 --num_layers 5
        --concat_hidden --max_epoch 100 --split_seed 42 --activation prelu)

# pannuke_col NAME MAG TISSUE_FLAG CLASSES BOTTLENECK LR DROPOUT INTER_DROPOUT BATCH PATIENCE
pannuke_col() {
    local name=$1 mag=$2 tissue=$3 cls=$4 bn=$5 lr=$6 dp=$7 ild=$8 bs=$9 pat=${10}
    local extra=(); [ -n "${tissue}" ] && extra=(--tissue_filter "${tissue}")
    for f in 1 2 3; do
        run "optuna/${name}/fold_${f}" "${PY}" "${FINETUNE}" "${COMMON[@]}" \
            --pannuke_mode --pannuke_magnification "${mag}" "${extra[@]}" \
            --num_classes "${cls}" --bottleneck_dim "${bn}" --lr "${lr}" --dropout "${dp}" \
            --inter_layer_dropout "${ild}" --batch_size "${bs}" --patience "${pat}" \
            --data_folder "${PANUKE_ROOT}" --fold "${f}" \
            --save_folder "${OUT}/optuna/${name}/fold_${f}" || exit 1
    done
}

# nucls_col NAME SUBDIR CLASSES BOTTLENECK LR DROPOUT INTER_DROPOUT BATCH PATIENCE
nucls_col() {
    local name=$1 sub=$2 cls=$3 bn=$4 lr=$5 dp=$6 ild=$7 bs=$8 pat=$9
    for f in 1 2 3 4 5; do
        run "optuna/${name}/fold_${f}" "${PY}" "${FINETUNE}" "${COMMON[@]}" \
            --num_classes "${cls}" --bottleneck_dim "${bn}" --lr "${lr}" --dropout "${dp}" \
            --inter_layer_dropout "${ild}" --batch_size "${bs}" --patience "${pat}" \
            --data_folder "${NUCLS_ROOT}/${sub}" --fold_dir "${SPLITS}" --fold "${f}" \
            --save_folder "${OUT}/optuna/${name}/fold_${f}" || exit 1
    done
}

if [ "${PROTOCOL}" = "optuna" ] || [ "${PROTOCOL}" = "both" ]; then
    pannuke_col p20_breast    20x Breast 5  64 9.533150909444961e-06  0.4 0.1  32 30
    pannuke_col p20_pancancer 20x ""     5 128 9.893739323307993e-06  0.2 0.05 32 15
    pannuke_col p40_breast    40x Breast 5 128 1.7485343367441064e-05 0.4 0.0  32 40
    pannuke_col p40_pancancer 40x ""     5 128 1.9988611538902346e-06 0.5 0.0  64 25
    nucls_col   nucls_main  rgb_new_graph_dataset_main  7 32 7.943580469788885e-05 0.1 0.0 32 30
    nucls_col   nucls_super rgb_new_graph_dataset_super 4 16 7.162315248151677e-05 0.3 0.0 32 30
fi

echo
echo "DONE -> ${OUT}"
echo "  shared: test_metrics.json under shared/<name>/<dataset>/"
echo "  optuna: finetune_cell_results.json under optuna/<name>/fold_*/"
echo "Published numbers to compare against: ${BUNDLE}/RESULTS.md"
