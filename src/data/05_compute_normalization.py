# Compute per-feature normalization statistics (mean, std) from saved
#
# python 05_compute_normalization.py \
#     --graph_path /path/to/saved_pt_graphs \
#     --sample_csv_path /path/to/sample_labels_rich.csv \
#     --split_csv_path /path/to/sample_split.csv \
#     --output_path /path/to/normalization.json

import json
import os

import fire
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def main(
    graph_path: str,
    sample_csv_path: str,
    split_csv_path: str,
    output_path: str,
):
    """
    Compute normalization statistics from training graphs.

    Args:
        graph_path:       Directory containing ``<sample_id>.pt`` graph files.
        sample_csv_path:  Path to ``sample_labels_rich.csv`` (must contain a
                          ``graph_path`` column).
        split_csv_path:   Path to ``sample_split.csv`` (columns: sample_id,
                          split).
        output_path:      Where to write the output JSON file.
    """

    # ---- Load data / split tables ------------------------------------------
    data_df = pd.read_csv(sample_csv_path)
    split_df = pd.read_csv(split_csv_path)

    train_samples = split_df.loc[
        split_df["split"] == "train", "sample_id"
    ].unique()
    train_mask = data_df["sample_id"].isin(train_samples)
    train_paths = data_df.loc[train_mask, "graph_path"].tolist()

    print(f"Found {len(train_paths)} training graphs")

    # ---- First pass: discover dimensions -----------------------------------
    sample = torch.load(train_paths[0], weights_only=False)
    x_dim = sample.x.size(1)
    edge_dim = sample.edge_attr.size(1) if sample.edge_attr is not None else 0
    print(f"Node feature dim (x): {x_dim}")
    print(f"Edge feature dim (edge_attr): {edge_dim}")

    # ---- Online mean / variance ----------------------------------
    x_sum = np.zeros(x_dim, dtype=np.float64)
    x_sq_sum = np.zeros(x_dim, dtype=np.float64)
    x_count_per_col = np.zeros(x_dim, dtype=np.float64)

    e_sum = np.zeros(edge_dim, dtype=np.float64)
    e_sq_sum = np.zeros(edge_dim, dtype=np.float64)
    e_count = np.zeros(edge_dim, dtype=np.float64)

    corrupted = []
    for path in tqdm(train_paths, desc="Computing statistics"):
        try:
            g = torch.load(path, weights_only=False)
        except (RuntimeError, Exception) as exc:
            corrupted.append(path)
            print(f"\nWARNING: Skipping corrupted file: {path}\n  Error: {exc}")
            continue

        # Node features
        x = g.x.numpy().astype(np.float64)
        nan_mask = np.isnan(x)
        if nan_mask.any():
            n_nan_nodes = nan_mask.any(axis=1).sum()
            nan_cols = np.where(nan_mask.any(axis=0))[0].tolist()
            print(f"\nWARNING: {n_nan_nodes} nodes with NaN in cols {nan_cols}: {path}")
        x_safe = np.where(nan_mask, 0.0, x)
        x_valid = (~nan_mask).astype(np.float64)
        x_sum += x_safe.sum(axis=0)
        x_sq_sum += (x_safe ** 2).sum(axis=0)
        x_count_per_col += x_valid.sum(axis=0)

        # Edge features
        if edge_dim > 0 and g.edge_attr is not None:
            e = g.edge_attr.numpy().astype(np.float64)
            e_sum += np.nansum(e, axis=0)
            e_sq_sum += np.nansum(e ** 2, axis=0)
            e_count += np.sum(~np.isnan(e), axis=0)

    if corrupted:
        print(f"\n{'='*60}")
        print(f"WARNING: {len(corrupted)} corrupted file(s) skipped.")
        print("Delete them and rerun step 04 to regenerate:")
        for p in corrupted:
            print(f"  {p}")
        print(f"{'='*60}\n")

    # ---- Compute mean / std ------------------------------------------------
    x_mean = x_sum / x_count_per_col
    x_var = (x_sq_sum / x_count_per_col) - (x_mean ** 2)
    x_std = np.sqrt(np.maximum(x_var, 1e-8))

    scale_vals = {
        "x": {
            "mean": x_mean.tolist(),
            "std": x_std.tolist(),
        },
    }

    if edge_dim > 0 and e_count.sum() > 0:
        e_mean = e_sum / e_count
        e_var = (e_sq_sum / e_count) - (e_mean ** 2)
        e_std = np.sqrt(np.maximum(e_var, 1e-8))
        scale_vals["edge_attr"] = {
            "mean": e_mean.tolist(),
            "std": e_std.tolist(),
        }

    # ---- Write JSON --------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scale_vals, f, indent=2)

    print(f"Normalization statistics written to {output_path}")
    print(f"  x:         {x_dim} dims, {int(x_count_per_col.min())}-{int(x_count_per_col.max())} valid nodes per col")
    if edge_dim > 0:
        print(f"  edge_attr: {edge_dim} dims, {int(e_count.min())}-{int(e_count.max())} valid edges per col")


if __name__ == "__main__":
    fire.Fire(main)
