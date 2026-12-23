# Experiment runners

One script per study. Each resolves its own inputs from variables with documented
defaults, so nothing is tied to a particular machine.

```bash
bash experiments/run_survival.sh                    # run it
DRY_RUN=1 bash experiments/run_survival.sh          # resolve and print, run nothing
RESULTS_ROOT=/my/bundles bash experiments/run_survival.sh
```

| Script | Study | Runtime |
|---|---|---|
| `run_adaptergnn.sh` | Parameter-efficient fine-tuning, cell-type identification | hours |
| `run_batch_effects.sh` | LISI site mixing plus permutation test | ~5 min |
| `run_homophily.sh` | Cell-graph homophily, per-node fat tails | ~4 min |
| `run_survival.sh` | Cox and Kaplan-Meier on TCGA-BRCA | ~1 min |
| `run_preprocessing_runtime.sh` | Tiles to cells to features to graphs (untimed, see below) | scales with tiles |
| `run_edge_updates.sh` | The shipped GrapHist++ model | see below |

## Shared variables

| Variable | Default | Meaning |
|---|---|---|
| `RESULTS_ROOT` | `$HOME/uni/mp_final_results` | the authors' result bundles: inputs plus the original outputs (not released) |
| `OUT_ROOT` | `$HOME/uni/graphist_repro` | where reruns write |
| `CONDA_ENV` | `graphist` | environment to activate |
| `DRY_RUN` | `0` | `1` prints every command without running it |

The runners never write inside `RESULTS_ROOT`, so a rerun cannot overwrite an original
result (the standalone `studies/homophily/compute_pooled_edge_homophily.py`, which no
runner calls, does write into the homophily bundle). Every input is checked before work
starts, and a missing one stops the run, with two exceptions: `run_survival.sh` warns
and skips a comparison model whose embeddings are missing, and the `embed` and `mil`
stages of `run_edge_updates.sh` leave the dataset inputs to the scripts they call.

## Running from the public data

The bundles are not released. The inputs they hold are public in the Hugging Face
repository [Ace3Z/graphist-v2](https://huggingface.co/Ace3Z/graphist-v2), under a
different layout. Point each runner's input variables at them as below, or call the
study scripts directly, as that repository's `DATA.md` shows for survival.

| Script | Input variables (default) | From the Hugging Face repository |
|---|---|---|
| `run_adaptergnn.sh` | `ADAPTER_DATA` (`$RESULTS_ROOT/adaptergnn/input_data`), `ADAPTER_CKPT`, `PANUKE_ROOT`, `NUCLS_ROOT` | extract `studies/adaptergnn/graphs_v1/{nucls,pannuke}.tar` into `ADAPTER_DATA`; set `ADAPTER_CKPT` to `baselines/graphist_v1/graphist_v1.pt` |
| `run_batch_effects.sh` | `BRCA_DATA_ROOT` (`$RESULTS_ROOT/batch_effect/input_data/TCGA/BRCA`) | a directory holding `DINO_ViTs_224_features/` (= `baselines/dinov2/`), `MAE_ViTs_224_features/` (= `baselines/mae/`), `graphist/` (= `baselines/graphist_v1/embeddings/`) and `sample_labels.csv` (= `labels/tcga_brca_slide_labels.csv`) |
| `run_homophily.sh` | `HOMOPHILY_DATA` (`$RESULTS_ROOT/homophily/input_data`) | extract `studies/adaptergnn/graphs_v1/{nucls,pannuke}.tar` into it and `studies/homophily/tiles/*.tar` into its `MP_raw/` |
| `run_survival.sh` | `SURVIVAL_SHARED` (`$RESULTS_ROOT/survival_analysis/shared`), `CLINICAL_TSV` | `CLINICAL_TSV` = `labels/tcga_brca_clinical.tsv`; `$SURVIVAL_SHARED/baselines/{dinov2,mae}` = `baselines/{dinov2,mae}`; the GrapHist++ embeddings have no variable and are read from `$RESULTS_ROOT/survival_analysis/FINAL_v2reg_vicreg_full/embeddings_vicreg_full`, so link `embeddings/slide/TCGA_BRCA` there |
| `run_edge_updates.sh` | `EDGE_BUNDLE` (`$RESULTS_ROOT/edge_updates/FINAL_v2reg_vicreg_full`), `CHECKPOINT` | `CHECKPOINT` = `graphist_v2.pt`; `EDGE_BUNDLE` only has to exist |
| `run_preprocessing_runtime.sh` | `PREPROC_BUNDLE` (`$RESULTS_ROOT/preproc_final`), `TILES` (`$HOME/uni/MP_raw/BACH/tiles`) | the raw tiles are not released, so point `TILES` at your own; `studies/preprocessing_runtime/` holds the original stage outputs and `run.log` |

## Per-script options

- `run_adaptergnn.sh`: `PROTOCOL=shared|optuna|both`. `shared` is one recipe
  across all six columns; Optuna replays the per-task tuned values, which cannot be
  re-derived because that search was unseeded (for NuCLS super they are the values
  of a single fold-1 run, not of the search). The runner issues the same commands as
  `studies/adaptergnn/mil_code/run_all.sh` (shared) and `run_optuna_repro.sh` (tuned).
- `run_homophily.sh`: `COHORTS=labelled|cellvit|both`. `cellvit` runs on the cached
  pseudo-labelled graphs; regenerating those needs the external CellViT++ checkout.
- `run_survival.sh`: `MODELS="v2reg dinov2 mae"` to compare encoders.
- `run_batch_effects.sh`: `N_PERM` (default 1000) controls the permutation test.
- `run_edge_updates.sh`: `STAGE=check|embed|mil|pretrain`, default `check`, which
  loads the released weights under the architecture they need and runs one forward
  pass. `pretrain` is roughly 89 GPU-hours and refuses to start without
  `CONFIRM_PRETRAIN=1`.
- `run_preprocessing_runtime.sh`: runs the three stages in order but times nothing
  itself; the per-stage timings reported in the Hugging Face DATA.md came from a wrapper that is not included.

## Reproduction status

Checked against the original result bundles:

| Study | Result |
|---|---|
| Batch effects | `metrics.csv` and `permutation_results.csv` byte-identical |
| Homophily | 140 metrics across 7 cohorts, all identical |
| Survival | C-index and log-likelihood identical to the original JSON |
| Edge updates | released checkpoint loads with 0 missing and 0 unexpected keys |
| Preprocessing | all three stages run and produce the expected outputs |
| AdapterGNN | full rerun matches 10 of the 12 original values within 1.07 percentage points (exceptions: tuned P20 PanCancer +4.99, NuCLS super -2.33); the reported adapter table is the rerun |
