#!/usr/bin/env bash
# Cell-graph homophily: what fraction of cells sit in a label-mixed neighbourhood,
# which is where a homophily-assuming GNN smooths incorrectly.
#
#   bash experiments/run_homophily.sh                    # both cohorts
#   COHORTS=labelled bash experiments/run_homophily.sh   # one of: labelled | cellvit | both
#   DRY_RUN=1 bash experiments/run_homophily.sh
#
# labelled: NuCLS and PanNuke, which carry ground-truth per-cell labels.
# cellvit : BACH, BRACS, BreakHis, which have none, so the graphs are pseudo-labelled.
#           This runs on the cached pseudo-labelled graphs. Regenerating those from
#           raw tiles needs the external CellViT++ checkout and weights and is a
#           separate step, not part of this script.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

banner "Homophily: per-node fat-tail analysis"
BUNDLE="${RESULTS_ROOT}/homophily"
need_dir HOMOPHILY_DATA "${BUNDLE}/input_data" "homophily input data" || exit 1

OUT="${OUT_ROOT}/homophily"
mkdir -p "${OUT}"
COHORTS="${COHORTS:-both}"
SEED="${SEED:-42}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_env

STUDY="${REPO_ROOT}/studies/homophily"
PY="${PY:-python}"

# main_fat_tail imports homophily_metrics from beside it.
cd "${STUDY}"

fat_tail() {
    local ds="$1" root="$2"
    run "fat_tail/${ds}" "${PY}" main_fat_tail.py \
        --dataset "${ds}" --data_root "${root}" --output_dir "${OUT}" --seed "${SEED}" || exit 1
}

if [ "${COHORTS}" = "labelled" ] || [ "${COHORTS}" = "both" ]; then
    fat_tail nucls_super  "${HOMOPHILY_DATA}/NuCLS"
    fat_tail nucls_main   "${HOMOPHILY_DATA}/NuCLS"
    fat_tail pannuke_20x  "${HOMOPHILY_DATA}/panuke"
    fat_tail pannuke_40x  "${HOMOPHILY_DATA}/panuke"
fi

if [ "${COHORTS}" = "cellvit" ] || [ "${COHORTS}" = "both" ]; then
    fat_tail bach     "${HOMOPHILY_DATA}/MP_raw/BACH"
    fat_tail breakhis "${HOMOPHILY_DATA}/MP_raw/BreakHis"
    fat_tail bracs    "${HOMOPHILY_DATA}/MP_raw/BRACS"
fi

echo
echo "DONE -> ${OUT}  (tail_metrics.json per dataset)"
echo "Published numbers to compare against: ${BUNDLE}/paper_metrics/"
