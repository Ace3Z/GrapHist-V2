#!/usr/bin/env bash
# Reproduce the GrapHist + AdapterGNN "this work / Optuna" table
# by re-running finetune_cell.py with the saved tuned HPs per column (Optuna best
# trials; NuCLS super: the argument set of a single fold-1 run)
# (NOT the shared-protocol defaults). Same data files as the shared run; Optuna protocol
# (class-weighted CE, 3-fold PanNuke / 5-fold NuCLS, split_seed=42, max_epoch=100).
set -u
FAILED=0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

default_path WT "${REPO_ROOT}"
default_path PY "$(command -v python3 || echo python3)"
default_path CKPT "$HOME/uni/mp_checkpoints/checkpoints/graphist/graphist.pt"
default_path PANUKE "$HOME/uni/data/panuke/processed"
default_path NUCLS "$HOME/uni/data/NuCLS/processed"
default_path OUT "$HOME/uni/adaptergnn_optuna_repro"
RUNNER="$WT/studies/adaptergnn/finetune_cell.py"
SPLITS="${SPLITS:-$NUCLS/train_test_splits}"

# explicit common knobs (backbone shape pinned by checkpoint; optuna protocol)
COMMON="--pretrained_checkpoint $CKPT --num_hidden 512 --num_layers 5 --concat_hidden --max_epoch 100 --split_seed 42 --activation prelu --num_workers 4"
# class_weights defaults True in finetune_cell.py (optuna protocol = weighted CE); we do NOT pass --no_class_weights.

export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT"
cd "$WT" || { echo "not a directory: $WT"; exit 1; }
ML="$OUT/master.log"
echo "START $(date -Is) | HEAD=$(git -C "$WT" rev-parse HEAD)" | tee -a "$ML"

# PanNuke: hold out fold f as test (f=1,2,3). args: name mag tissueflag classes bn lr dropout ild batch patience
run_pannuke () {
  name=$1; mag=$2; tissue=$3; classes=$4; bn=$5; lr=$6; dp=$7; ild=$8; bs=$9; pat=${10}
  echo ">>> [$name] START $(date -Is) :: mag=$mag $tissue classes=$classes bn=$bn lr=$lr dp=$dp ild=$ild bs=$bs pat=$pat" | tee -a "$ML"
  for f in 1 2 3; do
    mkdir -p "$OUT/$name/fold_$f"
    $PY "$RUNNER" $COMMON --pannuke_mode --pannuke_magnification "$mag" $tissue \
        --num_classes "$classes" --bottleneck_dim "$bn" --lr "$lr" --dropout "$dp" \
        --inter_layer_dropout "$ild" --batch_size "$bs" --patience "$pat" \
        --data_folder "$PANUKE" --fold "$f" --save_folder "$OUT/$name/fold_$f" \
        > "$OUT/$name/fold_$f.log" 2>&1
    rc=$?
    [ "$rc" -ne 0 ] && FAILED=$((FAILED + 1))
    echo "    [$name] fold $f rc=$rc $(date -Is)" | tee -a "$ML"
  done
  echo ">>> [$name] END $(date -Is)" | tee -a "$ML"
}

# NuCLS: 5-fold via CSVs. args: name datasetdir classes bn lr dropout ild batch patience
run_nucls () {
  name=$1; dd=$2; classes=$3; bn=$4; lr=$5; dp=$6; ild=$7; bs=$8; pat=$9
  echo ">>> [$name] START $(date -Is) :: dd=$dd classes=$classes bn=$bn lr=$lr dp=$dp ild=$ild bs=$bs pat=$pat" | tee -a "$ML"
  for f in 1 2 3 4 5; do
    mkdir -p "$OUT/$name/fold_$f"
    $PY "$RUNNER" $COMMON --num_classes "$classes" --bottleneck_dim "$bn" --lr "$lr" --dropout "$dp" \
        --inter_layer_dropout "$ild" --batch_size "$bs" --patience "$pat" \
        --data_folder "$NUCLS/$dd" --fold_dir "$SPLITS" --fold "$f" \
        --save_folder "$OUT/$name/fold_$f" \
        > "$OUT/$name/fold_$f.log" 2>&1
    rc=$?
    [ "$rc" -ne 0 ] && FAILED=$((FAILED + 1))
    echo "    [$name] fold $f rc=$rc $(date -Is)" | tee -a "$ML"
  done
  echo ">>> [$name] END $(date -Is)" | tee -a "$ML"
}

# ---- saved tuned HPs per column (recovered from the compute cluster saved runs): Optuna
#      best trials, except NuCLS super, the argument set of a single fold-1 run ----
run_pannuke p20_breast    20x "--tissue_filter Breast" 5  64 9.533150909444961e-06 0.4 0.1  32 30
run_pannuke p20_pancancer 20x ""                       5 128 9.893739323307993e-06 0.2 0.05 32 15
run_pannuke p40_breast    40x "--tissue_filter Breast" 5 128 1.7485343367441064e-05 0.4 0.0  32 40
run_pannuke p40_pancancer 40x ""                       5 128 1.9988611538902346e-06 0.5 0.0  64 25
run_nucls   nucls_main    rgb_new_graph_dataset_main   7  32 7.943580469788885e-05 0.1 0.0  32 30
run_nucls   nucls_super   rgb_new_graph_dataset_super  4  16 7.162315248151677e-05 0.3 0.0  32 30

echo "ALL DONE $(date -Is), $FAILED fold(s) failed" | tee -a "$ML"
exit $(( FAILED > 0 ))
