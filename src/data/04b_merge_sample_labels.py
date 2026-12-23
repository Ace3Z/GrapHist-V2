# Merge per-shard sample_labels_rich_shard*.csv files produced by
#
# python 04b_merge_sample_labels.py --output_path /path/to/graph_dataset

import glob
import os

import fire
import pandas as pd


def main(output_path: str):
    """
    Merge shard CSVs into a single sample_labels_rich.csv.

    Args:
        output_path: Directory containing sample_labels_rich_shard*.csv files
                     (same directory where .pt graph files are stored).
    """
    pattern = os.path.join(output_path, "sample_labels_rich_shard*.csv")
    shard_files = sorted(glob.glob(pattern))

    if not shard_files:
        print(f"ERROR: No shard CSV files found matching {pattern}")
        print("Make sure step 04 was run with num_shards > 1.")
        raise SystemExit(1)

    print(f"Found {len(shard_files)} shard CSV files")

    dfs = []
    for f in shard_files:
        df = pd.read_csv(f)
        print(f"  {os.path.basename(f)}: {len(df)} rows")
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)

    # Sanity checks
    expected_cols = {"graph_path", "sample_id", "label"}
    actual_cols = set(merged.columns)
    if not expected_cols.issubset(actual_cols):
        missing = expected_cols - actual_cols
        print(f"ERROR: Merged CSV is missing expected columns: {missing}")
        print(f"Found columns: {actual_cols}")
        raise SystemExit(1)

    n_unique = merged["graph_path"].nunique()
    n_total = len(merged)
    if n_unique < n_total:
        print(f"WARNING: {n_total - n_unique} duplicate graph_path entries found. "
              f"Dropping duplicates (keeping first).")
        merged = merged.drop_duplicates(subset="graph_path", keep="first")

    merged_path = os.path.join(output_path, "sample_labels_rich.csv")
    merged.to_csv(merged_path, index=False)
    print(f"\nMerged {len(merged)} rows into {merged_path}")
    print(f"  Unique sample_ids: {merged['sample_id'].nunique()}")
    print(f"  Label distribution:\n{merged['label'].value_counts().to_string()}")


if __name__ == "__main__":
    fire.Fire(main)
