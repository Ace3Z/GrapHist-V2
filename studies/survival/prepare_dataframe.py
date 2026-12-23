# Build the per-patient survival dataframe for TCGA-BRCA.
#
# python prepare_dataframe.py \
#     --embeddings_dir /path/to/embeddings/<model>/TCGA_BRCA \
#     --clinical_tsv /path/to/TCGA/BRCA/clinical.tsv \
#     --output_csv /path/to/tcga_brca_<model>_survival_analysis.csv

import os
import argparse

import h5py
import pandas as pd
from tqdm import tqdm

SUBMITTER_ID = "cases.submitter_id"
VITAL_STATUS = "demographic.vital_status"
DAYS_TO_DEATH = "demographic.days_to_death"
DAYS_TO_LAST_FOLLOW_UP = "diagnoses.days_to_last_follow_up"


def load_slide_embeddings(slides_root):
    """Return one mean-pooled embedding row per slide found under *slides_root*."""
    records = []

    for slide_dir_name in tqdm(sorted(os.listdir(slides_root)), desc=slides_root):
        slide_dir = os.path.join(slides_root, slide_dir_name)
        if not os.path.isdir(slide_dir):
            continue

        h5_path = os.path.join(slide_dir, "embeddings.h5")
        if not os.path.exists(h5_path):
            continue

        try:
            with h5py.File(h5_path, "r") as f:
                slide_vec = f["embeddings"][:].mean(axis=0)  # (n_tiles, d) -> (d,)
        except Exception as e:
            print(
                f"[WARN] reading {h5_path}: expected=readable embeddings dataset, "
                f"got={type(e).__name__}: {e}, fallback=slide skipped",
                flush=True,
            )
            continue

        records.append(
            {
                "slide_id": slide_dir_name,
                # TCGA case ID is the first 12 characters of the slide barcode
                "case_id": slide_dir_name[:12],
                **{f"e{i}": slide_vec[i] for i in range(slide_vec.shape[0])},
            }
        )

    return pd.DataFrame.from_records(records)


def build_patient_embeddings(embeddings_dir, splits):
    """Mean-pool slides into one embedding per patient across *splits*."""
    frames = []
    for split in splits:
        split_dir = os.path.join(embeddings_dir, split)
        if not os.path.isdir(split_dir):
            print(
                f"[WARN] split lookup: expected={split_dir}, got=missing, "
                f"fallback=split ignored",
                flush=True,
            )
            continue
        frames.append(load_slide_embeddings(split_dir))

    if not frames or all(f.empty for f in frames):
        raise FileNotFoundError(f"No slide embeddings found under {embeddings_dir}")

    slide_emb = pd.concat(frames, ignore_index=True)
    feature_cols = [c for c in slide_emb.columns if c.startswith("e")]
    patient_emb = slide_emb.groupby("case_id")[feature_cols].mean().reset_index()
    patient_emb.rename(columns={"case_id": SUBMITTER_ID}, inplace=True)

    print(f"Pooled {len(slide_emb)} slides into {len(patient_emb)} patients")
    return patient_emb


def build_survival_labels(clinical_tsv):
    """Extract (submitter_id, time, event) from the GDC clinical table."""
    clinical = pd.read_csv(clinical_tsv, sep="\t", low_memory=False)

    # Keep one row per patient
    clinical_pat = (
        clinical.sort_values(SUBMITTER_ID).drop_duplicates(SUBMITTER_ID).copy()
    )

    # TCGA encodes missing values as '--'
    for col in (DAYS_TO_DEATH, DAYS_TO_LAST_FOLLOW_UP):
        clinical_pat[col] = pd.to_numeric(clinical_pat[col], errors="coerce")

    # Event: 1 = dead, 0 = alive/censored
    clinical_pat["event"] = (clinical_pat[VITAL_STATUS] == "Dead").astype(int)

    # Time: days to death for deceased patients, else days to last follow-up
    clinical_pat["time"] = clinical_pat.apply(
        lambda r: (
            r[DAYS_TO_DEATH] if r["event"] == 1 else r[DAYS_TO_LAST_FOLLOW_UP]
        ),
        axis=1,
    )

    clinical_pat = clinical_pat.dropna(subset=["time"])
    print(f"Clinical labels available for {len(clinical_pat)} patients")

    return clinical_pat[[SUBMITTER_ID, "time", "event"]].copy()


def main():
    parser = argparse.ArgumentParser(
        description="Build the per-patient TCGA-BRCA survival dataframe."
    )
    parser.add_argument(
        "--embeddings_dir",
        required=True,
        help="Directory holding the per-split slide embeddings (e.g. .../<model>/TCGA_BRCA)",
    )
    parser.add_argument(
        "--clinical_tsv", required=True, help="GDC clinical.tsv for TCGA-BRCA"
    )
    parser.add_argument("--output_csv", required=True, help="Destination CSV")
    parser.add_argument(
        "--splits",
        default="train,test",
        help="Comma-separated split sub-directories to pool (default: train,test)",
    )
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    patient_emb = build_patient_embeddings(args.embeddings_dir, splits)
    survival_df = build_survival_labels(args.clinical_tsv)

    data = survival_df.merge(patient_emb, on=SUBMITTER_ID, how="inner")
    n_features = len([c for c in data.columns if c.startswith("e") and c != "event"])
    print(
        f"Merged dataframe: {len(data)} patients, {n_features} embedding features, "
        f"{int(data['event'].sum())} events"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    data.to_csv(args.output_csv, index=False)
    print(f"Saved survival data to {args.output_csv}")


if __name__ == "__main__":
    main()
