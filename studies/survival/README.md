# Survival Analysis (TCGA-BRCA)

Cox proportional-hazards and Kaplan-Meier survival analysis on patient-level
slide embeddings, reporting the concordance index (C-index) and the log-rank
p-value of the high- vs low-risk stratification.

## Method

1. **Patient embedding**: per-tile embeddings are mean-pooled into one vector
   per slide, and a patient's slides are averaged into one vector, adapting the
   case-level average pooling of Wulczyn et al. (2020).
2. **Labels**: `time` is days-to-death for deceased patients and
   days-to-last-follow-up for censored ones; `event` is 1 for death, 0 otherwise.
3. **Model**: a penalized Cox model (`penalizer=0.1`, needed at 512 covariates)
   on standardized embeddings; patients are split at the **median** risk score.
4. **Reported**: C-index, plus Kaplan-Meier curves and a log-rank test for the
   risk-group separation. A KMeans(k=2) clustering of the raw embedding space is
   also plotted as a model-free reference.

Note that `investigate.py` computes the C-index **in-sample** (the Cox model is fit on
the full cohort), matching the protocol of the results it is compared against.
`held_out.py` scores held-out patients instead.

## Usage

Step 1, build the per-patient dataframe:

```bash
python studies/survival/prepare_dataframe.py \
    --embeddings_dir /path/to/embeddings/<model>/TCGA_BRCA \
    --clinical_tsv   /path/to/TCGA/BRCA/clinical.tsv \
    --output_csv     /path/to/tcga_brca_<model>_survival_analysis.csv
```

Step 2, run the analysis:

```bash
python studies/survival/investigate.py \
    --input_csv  /path/to/tcga_brca_<model>_survival_analysis.csv \
    --output_dir /path/to/survival_outputs/<model> \
    --model_type <model>
```

Step 3, compare models on held-out patients, using the Step 1 CSV of each model (`graphmae` is
vanilla GrapHist; five repetitions of 5-fold cross-validation, about a minute for four models):

```bash
python studies/survival/held_out.py --input_csv \
    v2reg=/path/to/v2reg.csv graphmae=/path/to/graphmae.csv \
    mae=/path/to/mae.csv dinov2=/path/to/dinov2.csv
```

## Inputs

| Input | Expected layout |
|-------|-----------------|
| Slide embeddings | `<embeddings_dir>/{train,test}/<slide_barcode>/embeddings.h5`, with a dataset `embeddings` of shape `(n_tiles, d)`. The patient ID is the first 12 characters of the slide barcode. |
| Clinical table | GDC `clinical.tsv` with `cases.submitter_id`, `demographic.vital_status`, `demographic.days_to_death`, `diagnoses.days_to_last_follow_up`. |

The intermediate CSV holds one row per patient: `cases.submitter_id`, `time`,
`event`, and the embedding features `e0 … e{d-1}`.

## Outputs

Written to `--output_dir`:

- `<model>_survival_results.json`: C-index, log-likelihood, Cox summary, log-rank statistics
- `<model>_km_risk_groups.pdf`: Kaplan-Meier curves, high vs low Cox risk
- `<model>_km_clusters.pdf`: Kaplan-Meier curves by embedding cluster
- `<model>_patient_level_outputs.csv`: per-patient time, event, risk score and group

## Dependencies

Covered by the repository environment (`env.yaml`): `lifelines`, `scikit-learn`,
`matplotlib`, `pandas`, `h5py`, `tqdm`.
