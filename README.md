<p align="center">
  <table align="center" border="0" cellspacing="0" cellpadding="20">
    <tr>
      <td align="center" valign="middle">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="media/logos/uzh_dark.png">
          <img src="media/logos/uzh.png" height="55" alt="University of Zurich"/>
        </picture>
      </td>
      <td align="center" valign="middle">
        <img src="media/logos/epfl.png" height="55" alt="EPFL"/>
      </td>
    </tr>
  </table>
</p>

# GrapHist++: Edge-Aware Graph Self-Supervision for Histopathology

Code for the extension of [GrapHist](https://arxiv.org/abs/2603.00143v1) to **edge-informed**
cell graphs. GrapHist encodes each 224×224 tile as a sparse graph of cells and pre-trains an
ACM-GIN encoder with masked feature reconstruction. GrapHist++ builds on that recipe and adds two
things: each edge carries, besides the centroid distance, 74 descriptors of an oriented box between
the two cells and of its relation to them (75 dimensions in all), and a VICReg variance/covariance
term is added to the objective to mitigate the collapse of the representation. The comparison with
vanilla GrapHist is not a controlled ablation of the edge features: the baseline also differs in its
node input projection, distance weighting, normalization between layers, input standardization and
training recipe, so the margins below measure the extension as a whole.

- **Original paper:** [arXiv:2603.00143v1](https://arxiv.org/abs/2603.00143v1) · [code](https://github.com/ogutsevda/graphist) · [model](https://huggingface.co/ogutsevda/graphist)
- **Weights and data for this work:** [Ace3Z/graphist-v2](https://huggingface.co/Ace3Z/graphist-v2)

## What changed

| | GrapHist | GrapHist++ |
|---|---|---|
| Encoder | ACM-GIN | ACM-GINEConv |
| Edges | distance only (1-dim) | distance + 66 box and 8 relational descriptors (75-dim) |
| Objective | SCE reconstruction | SCE + VICReg variance/covariance |
| Parameters | 9.50 M | 10.53 M |

Edge features are projected **once**, before the first layer, and reused unchanged at every
layer. Column 0 of `edge_attr` is the centroid distance and is consumed as the message weight,
so the projection sees the remaining 74 columns.

Without the VICReg term the full pre-training run collapsed: reconstruction saturated around epoch
20, and at the end of training the leading principal component of the pooled embeddings carried half
the variance (`pca_1` 0.50; effective dimension below 4 of 512). A second 100-epoch run
with the same settings plus the VICReg term mitigates the collapse: its last logged spectrum, at
epoch 90, has `pca_1` 0.17 and effective dimension 11.9. The regularizer is training-only and adds
no inference cost.

## Results

Region-level MIL, transfer to unseen cohorts (test macro-F1 %, best of three MIL heads):

| | BRACS | BreakHis | BACH |
|---|:--:|:--:|:--:|
| GrapHist | 60.30 | 89.37 | 69.16 |
| **GrapHist++** | **69.00** | **95.53** | 68.98 |

On BACH the two are on par: the 0.18-point gap is below either standard deviation.

Survival on TCGA-BRCA (Cox PH, in-sample C-index): 0.793, against 0.76 for GrapHist, 0.72 MAE and
0.63 DINOv2 as published, a comparison that is not paired. The gain is not confirmed on held-out
patients: with five repetitions of 5-fold cross-validation the C-index is 0.604, on par with 0.617
for GrapHist, 0.587 for MAE and 0.560 for DINOv2, with standard deviations of 0.05 to 0.07 across
the folds (`studies/survival/held_out.py`).

Cell-type identification (test macro-F1 %, GrapHist++ against GrapHist): better on the four PanNuke
settings, 20× breast **58.57** vs 55.26, 20× pan-cancer **63.25** vs 58.78, 40× breast **58.38** vs
56.43 and 40× pan-cancer **63.35** vs 59.47; on par on both NuCLS taxonomies, 7-class 27.09 vs 26.57
and 4-class 45.74 vs 46.24.

Efficiency: 10.53 M parameters, 0.093 ms per patch at inference, 0.327 GB peak GPU memory (BACH,
batch size 48, H200).

## Repository structure

```
src/data/        preprocessing, segmentation to graphs (steps 01-05)
src/train/       pre-training, embedding generation, models
src/evaluate/    slide-, patch- and cell-level evaluation
src/common/      shared path and model resolution
experiments/     one runner per published experiment
studies/         self-contained analyses (see below)
tests/           fast checks that need no data
```

`studies/` holds four analyses that read precomputed embeddings or graphs: `adaptergnn/`
(parameter-efficient fine-tuning, pinned to the v1 backbone), `batch_effects/` (LISI site
mixing), `homophily/` (cell-graph homophily and its fat tail), `survival/` (Cox and
Kaplan-Meier).

## Installation

```bash
conda env create -f env.yaml && conda activate graphist
```

`dinov2` and `vision_mae` are GitHub-only and needed solely for the vision baselines. If you want
those, put the inner `dinov2/` package of [DINOv2](https://github.com/facebookresearch/dinov2) at
the repository root, and clone [MAE](https://github.com/facebookresearch/mae) as `vision_mae/`:

```bash
git clone https://github.com/facebookresearch/dinov2 /tmp/dinov2 && cp -r /tmp/dinov2/dinov2 ./dinov2
git clone https://github.com/facebookresearch/mae vision_mae
```

## Usage

Preprocessing runs in order and each step is a `fire` script, so flags come from the function
signature. `IMAGES` holds **one sub-directory per slide or patient**, not loose files, and
`LABELS_DIR` is the directory containing `sample_labels.csv`:

```bash
python src/data/01_cell_segmentation.py      --input_path IMAGES --output_path 01_seg
python src/data/02_cell_feature_extraction.py --input_path IMAGES --seg_path 01_seg \
       --output_path 02_feat --num_gpus 1                       # 96 features per cell
python src/data/03_graph_construction.py     --feat_path 02_feat --output_path 03_graphs \
       --dist_threshold 100                                     # Delaunay, 100 µm cutoff
python src/data/03b_edge_feature_extraction.py --input_path IMAGES --seg_path 01_seg \
       --graph_path 03_graphs --output_path 03b_edge --num_gpus 1   # 66 features per edge
python src/data/04_save_dataset.py           --feat_path 02_feat --edge_path 03_graphs \
       --edge_feat_path 03b_edge --clinical_data_path LABELS_DIR --output_path 04_dataset
python src/data/05_compute_normalization.py  --graph_path 04_dataset \
       --sample_csv_path 04_dataset/sample_labels_rich.csv \
       --split_csv_path SPLITS/sample_split.csv --output_path normalization.json
```

Pre-training defaults to the earlier `gineconv_pretrain` configuration, so the GrapHist++ recipe is
set explicitly:

```bash
RUN_NAME=gineconv_vicreg_full \
ENCODER_NORM=layer INPUT_MIN_STD=0.01 INPUT_CLIP=10 EDGE_DISTANCE_IN_PROJ=False \
VICREG_VAR_WEIGHT=0.05 VICREG_COV_WEIGHT=0.002 VICREG_GAMMA=1.0 \
    bash src/train/run_pretrain_gineconv.sh
```

`RUN_NAME` names the checkpoint directory, and it has to be `gineconv_vicreg_full` for the
embedding step to find it; the default, `gineconv_pretrain`, writes into that earlier run's slot
instead. The dataset is fixed to TCGA-BRCA inside the script.

**You probably do not want to run this.** Pre-training is roughly 89 GPU-hours on an H200 for
the released model, and about 79 without the VICReg term. The result is already published, so
download `graphist_v2.pt` and start from the embedding step instead. `experiments/run_edge_updates.sh`
runs pre-training only with `STAGE=pretrain`, and refuses even then unless you pass
`CONFIRM_PRETRAIN=1`, for the same reason.

A run writes `<run>_checkpoint.pt` whenever validation loss improves, so it holds the
**lowest-validation-loss** weights; `<run>_latest_checkpoint.pt` every epoch; and `<run>_final.pt`
at the end. Adding `SAVE_BY_EFFDIM=True` writes a fourth, `<run>_bestdim_checkpoint.pt`, holding
the highest effective dimension among epochs whose loss stays within tolerance of the best. A
graceful stop (SIGINT or SIGTERM) also writes `<run>_kill_checkpoint.pt`, from which the next launch
resumes. The released `graphist_v2.pt` is byte-identical to `<run>_checkpoint.pt`, and that is what
`MODEL=` resolves to.

`MODEL` selects which pre-trained encoder everything downstream uses:

| `MODEL` | Checkpoint | What it is |
|---|---|---|
| `vicreg_full` (default) | `gineconv_vicreg_full` | the release: GrapHist++ with VICReg |
| `ln_minstd_distw` | `gineconv_pretrain_ln_minstd_distw` | same architecture, no VICReg, so collapsed (not released) |
| `gineconv_pretrain` | `gineconv_pretrain` | an earlier architecture; backs only the earlier run's 43.5 on BRACS (not released) |

Embedding and evaluation take the architecture from `MODEL`, which defaults to the released
`vicreg_full`, so they need no architecture flags. They still need their inputs. `CHECKPOINT`
defaults to a local run's `gineconv_vicreg_full_checkpoint.pt`, so point it at the downloaded
`graphist_v2.pt`. `DATA_ROOT` must hold the cohort's `normalization.json`, `sample_split.csv` and
`sample_labels.csv`, with the graphs and their `sample_labels_rich.csv` under
`tiles_new_graph_dataset_with_edge_features_224/` (move or symlink the unpacked graphs and that
CSV there), and `STUDENT_ROOT` is where outputs go.
[`DATA.md`](https://huggingface.co/Ace3Z/graphist-v2/blob/main/DATA.md) shows how to unpack the
published graphs and rebase their paths:

```bash
CHECKPOINT=/path/to/graphist_v2.pt DATA_ROOT=/path/to/BACH STUDENT_ROOT=/path/to/work \
    DATASET=BACH bash src/train/run_generate_embs.sh
DATA_ROOT=/path/to/BACH STUDENT_ROOT=/path/to/work DATASET=BACH bash src/evaluate/run_mil_slide.sh
```

Calling `generate_embs.py` directly, four arguments decide whether the weights load at all:
`--encoder/--decoder acm_gineconv`, `--encoder_norm layer`, `--edge_distance_in_proj False` and
`--concat_hidden True`. The first three defaults belong to other models (`acm_gin` to the per-layer
edge variant, the other two to `gineconv_pretrain`), so leaving any of them out raises a key or shape
error; `--concat_hidden` already defaults to `True`. `--input_min_std 0.01 --input_clip 10` are
input standardization rather than architecture: omit them and the weights still load, but the
embeddings differ from the release.
`--scale` picks the granularity: `slide`, `patch` or `cell`.

Each of these runs on one GPU. The published results were produced on the EPFL Research
Computing Platform (RCP), scheduled with Run:ai (H200 node pool, 1 GPU, 32-64 GB of memory per
job); the submission wrappers are not included, because they depend on that cluster's images and
job launcher. The scripts above are what the wrappers invoked and they carry no cluster dependency.

## Reproducing the published numbers

```bash
bash experiments/run_survival.sh              # Cox and Kaplan-Meier
bash experiments/run_homophily.sh             # homophily and per-node fat tails
bash experiments/run_batch_effects.sh         # LISI site mixing
bash experiments/run_edge_updates.sh          # load the released checkpoint
bash experiments/run_adaptergnn.sh            # parameter-efficient fine-tuning
bash experiments/run_preprocessing_runtime.sh # preprocessing stages 01-03, untimed; the Hugging Face DATA.md reports the original timings
```

Every runner resolves its inputs from documented environment variables and `DRY_RUN=1` prints
what it would do. See [`experiments/README.md`](experiments/README.md) for the variables and
[`tests/README.md`](tests/README.md) for the checks that need no data.

## Acknowledgements and citation

The code builds on the original [GrapHist code](https://github.com/ogutsevda/graphist) (Apache
License 2.0), and the architecture adapts [GraphMAE](https://github.com/THUDM/GraphMAE) and
[ACM-GNN](https://github.com/SitaoLuan/ACM-GNN). VICReg follows
[Bardes et al.](https://arxiv.org/abs/2105.04906).

```bibtex
@misc{ogut2026graphist,
    title  = {GrapHist: Graph Self-Supervised Learning for Histopathology},
    author = {Sevda {\"O}{\u{g}}{\"u}t and C{\'e}dric Vincent-Cuaz and Natalia Dubljevic and
              Carlos Hurtado and Vaishnavi Subramanian and Pascal Frossard and Dorina Thanou},
    year   = {2026},
    eprint = {2603.00143v1},
    url    = {https://arxiv.org/abs/2603.00143v1},
}
```

This extension was carried out by [Mahbod Tajdini](https://mahbodtajdini.com) and
[Tomás Gadea Alcaide](https://tomasgadea.com/) at LTS4, EPFL, in collaboration with the
University of Zurich.

Released under the [MIT licence](LICENSE); code taken or adapted from GrapHist keeps its
[Apache-2.0 licence](LICENSE-APACHE).
