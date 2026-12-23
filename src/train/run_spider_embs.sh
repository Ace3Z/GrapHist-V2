#!/bin/bash
set -eo pipefail
export PYTHONUNBUFFERED=1

# Generate patch-level embeddings for a preprocessed SPIDER organ and run the
# LogReg probe (main_patch_sevda.py) in one go -> the test macro-F1 for ICLR
# Table 4 is printed at the end of the job log.
#
# Assumes preprocessing is complete: <WORK>/04_dataset (96-dim x, 75-dim edge_attr),
# <WORK>/normalization.json, <WORK>/metadata.csv all exist.
#
# Usage (inside job): ORGAN=breast TAG=vicreg_full bash run_spider_embs.sh
# Env vars:
#   ORGAN  - spider organ (default: breast)
#   WORK   - working root (default: $STUD/spider/$ORGAN)
#   TAG    - embeddings/results namespace (default: vicreg_full)
#   CKPT   - checkpoint path (default: the vicreg_full checkpoint)

# Repo root + shared path resolution. Every path below can be overridden
# from the environment; see src/common/cluster_env.sh.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/src/common/cluster_env.sh"

# Activate environment
activate_conda_env
default_path STUDENT_ROOT /path/to/workspace
STUD="${STUDENT_ROOT}"
REPO="${REPO:-${REPO_ROOT}}"
ORGAN="${ORGAN:-breast}"
WORK="${WORK:-$STUD/spider/$ORGAN}"
TAG="${TAG:-vicreg_full}"
CKPT="${CKPT:-$STUD/checkpoints/gineconv_vicreg_full/gineconv_vicreg_full_checkpoint.pt}"
EMB_DIR="$STUD/embeddings/$TAG/SPIDER_${ORGAN}"

echo "===== SPIDER patch embeddings + probe ====="
echo "  Organ:      ${ORGAN}"
echo "  Tag:        ${TAG}"
echo "  Checkpoint: ${CKPT}"
echo "  Work:       ${WORK}"
echo "  Emb dir:    ${EMB_DIR}"
echo "==========================================="

# ---- embeddings (GPU) ----
cd "$REPO/src/train"
require_inputs "SPIDER embeddings" \
    "$CKPT" \
    "$WORK/normalization.json" \
    "$WORK/04_dataset" \
    "$WORK/metadata.csv" || exit 1

python generate_embs.py --dataset "SPIDER_${ORGAN}" --scale patch --seed 0 \
    --checkpoint_path "$CKPT" \
    --scale_vals_path "$WORK/normalization.json" \
    --output_dir "$EMB_DIR" \
    --sample_data_folder "$WORK/04_dataset" \
    --sample_split_folder "$WORK" \
    --encoder acm_gineconv --decoder acm_gineconv \
    --num_hidden 512 --num_layers 5 --mask_rate 0.5 --replace_rate 0.1 \
    --alpha_l 3 --activation prelu --concat_hidden True \
    --encoder_norm layer --input_norm none --normalize_input True \
    --input_min_std 0.01 --input_clip 10 --edge_distance_in_proj False \
    --batch_size 2048 --num_workers 4

# ---- probe (CPU) -> prints F1 (macro) ----
cd "$REPO/src/evaluate"
python main_patch_sevda.py --dataset "SPIDER-${ORGAN}-${TAG}" \
    --embs_dir "$EMB_DIR" \
    --metadata_csv "$WORK/metadata.csv" \
    --out_path "$STUD/results/$TAG/SPIDER_${ORGAN}/patch_metrics.json"
