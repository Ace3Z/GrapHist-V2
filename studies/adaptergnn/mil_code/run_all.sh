#!/usr/bin/env bash
# Reproduce the GrapHist + AdapterGNN v2 "shared protocol" table.
# Runs the six columns sequentially on a single GPU using only committed
# code from the checkout this script lives in (override REPO to point elsewhere).
set -u
FAILED=0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# This script runs the committed code in its own checkout, so REPO is that
# checkout unless pointed elsewhere. Everything else is data the run needs.
default_path REPO "${REPO_ROOT}"
default_path PY "$(command -v python3 || echo python3)"
default_path CKPT "$HOME/uni/mp_checkpoints/checkpoints/graphist/graphist.pt"
default_path PANUKE "$HOME/uni/data/panuke/processed"
default_path NUCLS "$HOME/uni/data/NuCLS/processed"
default_path OUT "$HOME/uni/adaptergnn_shared_repro"
RUNNER="$REPO/studies/adaptergnn/mil_code/main_adaptergnn_with_cv_cell.py"
NUCLS_FOLDS="${NUCLS_FOLDS:-$NUCLS/train_test_splits}"

export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT"
cd "$REPO" || { echo "no repo $REPO"; exit 1; }

ML="$OUT/master.log"
echo "START $(date -Is) | repo_HEAD=$(git -C "$REPO" rev-parse HEAD) | ckpt=$CKPT" | tee -a "$ML"

run () {
  name="$1"; shift
  echo ">>> [$name] START $(date -Is) :: $*" | tee -a "$ML"
  "$PY" "$RUNNER" "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && FAILED=$((FAILED + 1))
  echo ">>> [$name] END rc=$rc $(date -Is)" | tee -a "$ML"
}

run p20_breast --dataset panuke_20x --organ breast --feature_set new \
    --data_root "$PANUKE" --pretrained_checkpoint "$CKPT" --save_dir "$OUT/p20_breast"
run p20_all    --dataset panuke_20x --organ all    --feature_set new \
    --data_root "$PANUKE" --pretrained_checkpoint "$CKPT" --save_dir "$OUT/p20_all"
run p40_breast --dataset panuke_40x --organ breast --feature_set new \
    --data_root "$PANUKE" --pretrained_checkpoint "$CKPT" --save_dir "$OUT/p40_breast"
run p40_all    --dataset panuke_40x --organ all    --feature_set new \
    --data_root "$PANUKE" --pretrained_checkpoint "$CKPT" --save_dir "$OUT/p40_all"
run nucls_main  --dataset NuCLS_main  --feature_set new \
    --data_root "$NUCLS" --fold_dir "$NUCLS_FOLDS" --pretrained_checkpoint "$CKPT" --save_dir "$OUT/nucls_main"
run nucls_super --dataset NuCLS_super --feature_set new \
    --data_root "$NUCLS" --fold_dir "$NUCLS_FOLDS" --pretrained_checkpoint "$CKPT" --save_dir "$OUT/nucls_super"

echo "ALL DONE $(date -Is), $FAILED column(s) failed" | tee -a "$ML"
exit $(( FAILED > 0 ))
