#!/usr/bin/env bash
# Edge-informed GrapHist++: the shipped model. Three stages, in order.
#
#   bash experiments/run_edge_updates.sh                    # check only (default)
#   STAGE=embed bash experiments/run_edge_updates.sh        # embed from the released checkpoint
#   STAGE=mil   bash experiments/run_edge_updates.sh        # slide-level MIL on those embeddings
#   STAGE=pretrain CONFIRM_PRETRAIN=1 bash experiments/run_edge_updates.sh
#
# STAGE defaults to `check`, which verifies the checkpoint loads under the exact
# architecture the released weights need and stops. Pre-training is roughly 89
# GPU-hours, so it will not start without CONFIRM_PRETRAIN=1: an accidental launch
# would occupy the GPU for days.
#
# Model selection (checkpoint plus its architecture) comes from src/common/cluster_env.sh,
# so the two cannot drift apart. MODEL defaults to the released vicreg_full.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

banner "Edge updates: GrapHist++ (ACM-GINEConv + VICReg)"
BUNDLE="${RESULTS_ROOT}/edge_updates"
STAGE="${STAGE:-check}"
DATASET="${DATASET:-BACH}"

need_dir EDGE_BUNDLE "${BUNDLE}/FINAL_v2reg_vicreg_full" "edge-updates bundle" || exit 1
# The result bundle ships graphist_V2.pt; the HuggingFace release publishes the same
# weights as graphist_v2.pt. Accept either, since Linux is case-sensitive.
if [ -z "${CHECKPOINT:-}" ]; then
    for c in "${EDGE_BUNDLE}/graphist_V2.pt" "${EDGE_BUNDLE}/graphist_v2.pt"; do
        [ -f "$c" ] && CHECKPOINT="$c" && break
    done
fi
if [ -z "${CHECKPOINT:-}" ] || [ ! -f "${CHECKPOINT}" ]; then
    echo "[ERROR] checkpoint not found: ${EDGE_BUNDLE}/graphist_{V2,v2}.pt" >&2; exit 1
fi
printf '  %-16s %s\n' CHECKPOINT "${CHECKPOINT}"
printf '  %-16s %s\n' STAGE "${STAGE}"

OUT="${OUT_ROOT}/edge_updates"
mkdir -p "${OUT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_env

# CHECKPOINT is already set, so select_model fills in only the architecture, which
# is what the released weights were trained with.
select_model || exit 1
echo "  arch: encoder_norm=${ENCODER_NORM} input_min_std=${INPUT_MIN_STD}" \
     "input_clip=${INPUT_CLIP} edge_distance_in_proj=${EDGE_DISTANCE_IN_PROJ}"

case "${STAGE}" in
  check)
    # Load the released weights under that architecture. A mismatch surfaces here
    # as a key or shape error rather than as quietly wrong embeddings later.
    run "check/load_checkpoint" "${PY:-python}" "${REPO_ROOT}/experiments/check_checkpoint.py" \
        --checkpoint "${CHECKPOINT}" || exit 1
    echo
    echo "Checkpoint loads. Re-run with STAGE=embed to generate embeddings,"
    echo "then STAGE=mil for the slide-level table."
    ;;

  embed)
    run "embed/${DATASET}" env DATASET="${DATASET}" CHECKPOINT="${CHECKPOINT}" \
        EMB_TAG="${EMB_TAG:-vicreg_full}" STUDENT_ROOT="${OUT}" \
        bash "${REPO_ROOT}/src/train/run_generate_embs.sh" || exit 1
    ;;

  mil)
    run "mil/${DATASET}" env DATASET="${DATASET}" ENCODER="${ENCODER:-vicreg_full}" \
        STUDENT_ROOT="${OUT}" \
        bash "${REPO_ROOT}/src/evaluate/run_mil_slide.sh" || exit 1
    ;;

  pretrain)
    if [ "${CONFIRM_PRETRAIN:-0}" != "1" ]; then
        echo
        echo "[ABORT] pre-training is about 89 GPU-hours and was not confirmed." >&2
        echo "        Re-run with CONFIRM_PRETRAIN=1 if that is what you want." >&2
        exit 1
    fi
    run "pretrain" env RUN_NAME="${RUN_NAME:-gineconv_vicreg_full}" \
        VICREG_VAR_WEIGHT=0.05 VICREG_COV_WEIGHT=0.002 \
        ENCODER_NORM=layer INPUT_MIN_STD=0.01 INPUT_CLIP=10 EDGE_DISTANCE_IN_PROJ=False \
        STUDENT_ROOT="${OUT}" \
        bash "${REPO_ROOT}/src/train/run_pretrain_gineconv.sh" || exit 1
    ;;

  *)
    echo "[ERROR] unknown STAGE=${STAGE} (expected check, embed, mil or pretrain)" >&2
    exit 1 ;;
esac

echo
echo "DONE -> ${OUT}"
echo "Published artifacts to compare against: ${BUNDLE}/BEST_MODEL_ARTIFACT_MAP.md"
