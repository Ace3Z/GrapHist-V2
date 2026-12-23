#!/usr/bin/env bash
# Survival analysis on TCGA-BRCA: Cox proportional hazards plus Kaplan-Meier risk
# groups, run per model so the encoders can be compared on the same patients.
#
#   bash experiments/run_survival.sh                  # the released model
#   MODELS="v2reg dinov2 mae" bash experiments/run_survival.sh
#   DRY_RUN=1 bash experiments/run_survival.sh
#
# prepare_dataframe.py joins per-slide embeddings to the clinical table and writes
# one row per patient; investigate.py fits the model on that CSV.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

banner "Survival analysis: Cox + Kaplan-Meier on TCGA-BRCA"
BUNDLE="${RESULTS_ROOT}/survival_analysis"
need_dir SURVIVAL_SHARED "${BUNDLE}/shared"              "survival shared data" || exit 1
need_dir CLINICAL_TSV    "${SURVIVAL_SHARED}/clinical.tsv" "GDC clinical table" || exit 1

OUT="${OUT_ROOT}/survival"
mkdir -p "${OUT}"
MODELS="${MODELS:-v2reg}"
require_env

STUDY="${REPO_ROOT}/studies/survival"
PY="${PY:-python}"

# embeddings_for <model> -> the directory holding that model's per-split slide
# embeddings. prepare_dataframe.py expects the level that contains train/ and
# test/, which is one below the per-model directory. The released model ships
# under its own bundle; the comparison encoders sit in shared/.
embeddings_for() {
    local root
    case "$1" in
        v2reg|vicreg_full) root="${BUNDLE}/FINAL_v2reg_vicreg_full/embeddings_vicreg_full" ;;
        *)                 root="${SURVIVAL_SHARED}/baselines/$1" ;;
    esac
    # Accept either layout: <root>/train or <root>/<dataset>/train.
    if [ -d "${root}/train" ] || [ -d "${root}/test" ]; then
        echo "${root}"
    elif [ -d "${root}/${SURVIVAL_DATASET:-TCGA_BRCA}/train" ]; then
        echo "${root}/${SURVIVAL_DATASET:-TCGA_BRCA}"
    else
        echo "${root}"
    fi
}

for model in ${MODELS}; do
    EMB="$(embeddings_for "${model}")"
    if [ ! -d "${EMB}" ]; then
        echo "[WARN] no embeddings for '${model}' at ${EMB}, skipping" >&2
        continue
    fi
    CSV="${OUT}/${model}_survival.csv"
    run "survival/${model}/prepare" "${PY}" "${STUDY}/prepare_dataframe.py" \
        --embeddings_dir "${EMB}" \
        --clinical_tsv   "${CLINICAL_TSV}" \
        --output_csv     "${CSV}" || exit 1
    run "survival/${model}/fit" "${PY}" "${STUDY}/investigate.py" \
        --input_csv  "${CSV}" \
        --output_dir "${OUT}/${model}" \
        --model_type "${model}" || exit 1
done

echo
echo "DONE -> ${OUT}"
echo "Published numbers to compare against: ${BUNDLE}/FINAL_v2reg_vicreg_full/results/"
