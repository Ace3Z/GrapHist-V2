#!/usr/bin/env bash
# Full-regen reproduction: re-pool per-slide embeddings from the compute cluster's raw H5
# (fresh output dir -> no cache -> reads H5, pools, writes cache), then analysis
# + permutation. Set BRCA_DATA_ROOT to point at the embeddings.
set -u
export CUDA_VISIBLE_DEVICES=0
PY="${PY:-$(command -v python3)}"
# The analysis scripts live beside this runner.
DEV="${DEV:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ -z "${OUT:-}" ]; then
    OUT="$HOME/uni/batch_effect_repro/full_regen"
    echo "[WARN] OUT not set, falling back to $OUT" >&2
fi
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$DEV" || { echo "no dev dir"; exit 1; }
ML="$OUT/run.log"
echo "FULLREGEN START $(date -Is)" | tee -a "$ML"
$PY batch_effect_analysis.py --output-dir "$OUT" > "$OUT/analysis.log" 2>&1
rc_analysis=$?
echo "analysis rc=$rc_analysis $(date -Is)" | tee -a "$ML"
$PY permutation_lisi.py --output-dir "$OUT" > "$OUT/perm.log" 2>&1
rc_perm=$?
echo "perm rc=$rc_perm $(date -Is)" | tee -a "$ML"
echo "FULLREGEN DONE $(date -Is)" | tee -a "$ML"
exit $(( rc_analysis != 0 || rc_perm != 0 ))
