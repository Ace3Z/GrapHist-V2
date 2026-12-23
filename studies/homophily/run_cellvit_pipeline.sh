#!/usr/bin/env bash
# CellViT++ pseudo-label pipeline: provenance of the label-free cell graphs.
#
# This regenerates the CellViT++ pseudo-labelled cell graphs for the unlabelled
# breast cohorts (BACH / BRACS / BreakHis) and the follow-up tail statistics. It is
# NOT runnable from this bundle alone: it needs the external CellViT-Plus-Plus repo +
# CellViT-SAM-H-x40 weights + the nucls_super classifier head + the raw tiles. The
# bundle ships the *output* of stage 1
# (input_data/MP_raw/<cohort>/tiles_new_graph_dataset_224_cellvit_nucls_super/), so
# The fat-tail numbers reproduce from the bundle via
# the cached pseudo-labels without re-running this.
#
# Validation gate: the nucls_super labeller is validated on the NuCLS fold-1 test
# (263 FOVs, 5308 matched cells; ARI=0.560, kappa=0.709; gate ARI>=0.5) using the
# upstream CellViT++ eval (inference_cellvit_experiment_nucls.py) — that gate lives in
# the upstream repo, not here. (The earlier PanNuke + CellViT-256 pre-check was dropped.)
#
# Set these to your local CellViT++ install before running:
CELLVIT_REPO="${CELLVIT_REPO:-$HOME/uni/CellViT-Plus-Plus}"
SAM_H_WEIGHTS="${SAM_H_WEIGHTS:-$HOME/uni/CellViT_weights/CellViT-SAM-H-x40.pth}"
NUCLS_SUPER_PTH="${NUCLS_SUPER_PTH:-$CELLVIT_REPO/checkpoints/classifier/sam-h/nucls_super.pth}"
MP_RAW="${MP_RAW:-$HOME/uni/MP_raw}"           # raw tiles + StarDist features per cohort
PY="${PY:-$(command -v python3)}"
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
export CUDA_VISIBLE_DEVICES=0

for p in "$CELLVIT_REPO" "$SAM_H_WEIGHTS" "$NUCLS_SUPER_PTH" "$MP_RAW"; do
  [ -e "$p" ] || { echo "[ABORT] missing external dependency: $p"; echo "         set CELLVIT_REPO / SAM_H_WEIGHTS / NUCLS_SUPER_PTH / MP_RAW. Not bundled."; exit 1; }
done
cd "$HERE" || exit 1

echo ">>> [1/2] generate CellViT++ (SAM-H x40 + nucls_super head) pseudo-labelled graphs"
for c in bach bracs breakhis; do
  $PY cellvit_tile_label_pipeline.py --cohort "$c" --data_root "$MP_RAW" \
      --cellvit_repo "$CELLVIT_REPO" --sam_h_weights "$SAM_H_WEIGHTS" --nucls_super_pth "$NUCLS_SUPER_PTH" \
    || { echo "[ERROR] pseudo-labelling failed for $c" >&2; exit 1; }
done   # -> $MP_RAW/<COHORT>/tiles_new_graph_dataset_224_cellvit_nucls_super/*.pt

echo ">>> [2/2] stat-reviewer follow-up (slide-clustered bootstrap CI, baselines, distance bands)"
$PY fat_tail_followup.py \
  || { echo "[ERROR] follow-up analysis failed" >&2; exit 1; }
# reads MP_raw graphs; writes $FAT_TAIL_OUT/<cohort>/followup_analysis.json

echo "DONE. Then reproduce the headline numbers from the generated graphs:"
echo "  python bach_fattail_cellvit.py --help"
# Alternative Option-A path (CellViT cells as nodes, not StarDist+match):
#   05_cellvit_inference.py --input_path <tiles> --weights $SAM_H_WEIGHTS \
#       --output_path <csv_dir> --cellvit_repo $CELLVIT_REPO --source_mpp <mpp>
#   bach_fattail_cellvit.py --pseudolabels_dir <csv_dir> --output <bach_optionA.json>
