#!/usr/bin/env bash
# Preprocessing runtime: the per-patch cost of turning tiles into cell graphs.
# Segmentation, feature extraction and graph construction, run in order. Nothing is
# timed here: the published per-stage timings came from a wrapper that is not included.
#
#   bash experiments/run_preprocessing_runtime.sh
#   TILES=/path/to/tiles bash experiments/run_preprocessing_runtime.sh
#   DRY_RUN=1 bash experiments/run_preprocessing_runtime.sh
#
# Stage 01 is CPU-only in the published run (StarDist), stage 02 uses the GPU and
# stage 03 runs on the CPU. Timing is only comparable against the published figures
# on comparable hardware, so treat a rerun elsewhere as a sanity check rather than a match.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

banner "Preprocessing runtime: tiles -> cells -> features -> graphs"
BUNDLE="${RESULTS_ROOT}/preproc_final"
need_dir PREPROC_BUNDLE "${BUNDLE}" "preprocessing bundle" || exit 1

# The published run used the BACH tiles. Point TILES elsewhere to time your own.
default_path MP_RAW "${HOME}/uni/MP_raw"
TILES="${TILES:-${MP_RAW}/BACH/tiles}"
if [ ! -d "${TILES}" ]; then
    echo "[ERROR] no tiles at ${TILES}" >&2
    echo "        set TILES to a directory of input patches." >&2
    exit 1
fi
printf '  %-16s %s\n' TILES "${TILES}"

OUT="${OUT_ROOT}/preprocessing_runtime"
mkdir -p "${OUT}"
DIST_THRESHOLD="${DIST_THRESHOLD:-100}"
NUM_GPUS="${NUM_GPUS:-1}"
require_env

DATA="${REPO_ROOT}/src/data"
PY="${PY:-python}"

# Stage 01 ran on CPU in the published measurement; keep that so the s/patch
# figure stays comparable rather than silently becoming a GPU number.
run "01_cell_segmentation (CPU)" env CUDA_VISIBLE_DEVICES="" "${PY}" \
    "${DATA}/01_cell_segmentation.py" \
    --input_path "${TILES}" --output_path "${OUT}/01_segmented_cells" || exit 1

run "02_cell_feature_extraction (GPU)" "${PY}" "${DATA}/02_cell_feature_extraction.py" \
    --input_path "${TILES}" --seg_path "${OUT}/01_segmented_cells" \
    --output_path "${OUT}/02_features" --num_gpus "${NUM_GPUS}" || exit 1

run "03_graph_construction" "${PY}" "${DATA}/03_graph_construction.py" \
    --feat_path "${OUT}/02_features" --output_path "${OUT}/03_graphs" \
    --dist_threshold "${DIST_THRESHOLD}" || exit 1

echo
echo "DONE -> ${OUT}"
echo "Published run log to compare against: ${BUNDLE}/run.log"
