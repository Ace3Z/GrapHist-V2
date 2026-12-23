import os
import re
import sys
import glob
import fire
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp

from torch_geometric.data import Dataset, Data


# ---------------------------------------------------------------------------
# Relational edge features (computed from node + edge data)
# ---------------------------------------------------------------------------

def _compute_relational_edge_features(
    node_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    merged_edge_df: pd.DataFrame,
    edge_feat_cols: list,
) -> np.ndarray:
    """
    Compute 8 relational features for each edge from node and edge data.

    Features (in order):
        0. cos(2*theta) — edge direction, invariant to edge orientation
        1. sin(2*theta) — edge direction, invariant to edge orientation
        2. cell_size_ratio — min(area_a, area_b) / max(area_a, area_b)
        3. color_contrast_R — mean_R_edge - avg(mean_R_nodeA, mean_R_nodeB)
        4. color_contrast_G — mean_G_edge - avg(mean_G_nodeA, mean_G_nodeB)
        5. color_contrast_B — mean_B_edge - avg(mean_B_nodeA, mean_B_nodeB)
        6. texture_contrast_contrast — mean_contrast_edge - avg(nodes)
        7. texture_contrast_homogeneity — mean_homogeneity_edge - avg(nodes)

    Args:
        node_df:          Full node CSV as DataFrame (includes metadata cols).
        edges_df:         Edge CSV with row_id_1, row_id_2, distance.
        merged_edge_df:   Left-joined edge features (aligned to edges_df rows).
        edge_feat_cols:   Column names of the 66 edge image features.

    Returns:
        (E, 8) float32 array.
    """
    E = len(edges_df)
    relational = np.zeros((E, 8), dtype=np.float32)

    ids_a = edges_df["row_id_1"].values
    ids_b = edges_df["row_id_2"].values

    # --- 1. Edge direction vector: (cos 2θ, sin 2θ) ---
    if "center_X" in node_df.columns and "center_Y" in node_df.columns:
        cx = node_df["center_X"].values
        cy = node_df["center_Y"].values
        dx = cx[ids_b] - cx[ids_a]  # row direction
        dy = cy[ids_b] - cy[ids_a]  # col direction
        theta = np.arctan2(dy, dx)
        relational[:, 0] = np.cos(2 * theta).astype(np.float32)
        relational[:, 1] = np.sin(2 * theta).astype(np.float32)

    # --- 2. Cell size ratio ---
    if "area" in node_df.columns:
        area = node_df["area"].values
        area_a = area[ids_a]
        area_b = area[ids_b]
        max_area = np.maximum(area_a, area_b)
        min_area = np.minimum(area_a, area_b)
        safe_max = np.where(max_area > 0, max_area, 1.0)
        relational[:, 2] = (min_area / safe_max).astype(np.float32)

    # --- 3. Color contrast (edge vs avg of endpoint nodes) ---
    for i, ch in enumerate(("R", "G", "B")):
        node_col = f"mean_intensity_{ch}"
        edge_col = f"mean_intensity_{ch}"
        if node_col in node_df.columns and edge_col in edge_feat_cols:
            node_mean_a = node_df[node_col].values[ids_a]
            node_mean_b = node_df[node_col].values[ids_b]
            node_avg = (node_mean_a + node_mean_b) / 2.0
            edge_val = merged_edge_df[edge_col].fillna(0.0).values
            relational[:, 3 + i] = (edge_val - node_avg).astype(np.float32)

    # --- 4. Texture contrast (edge vs avg of endpoint nodes) ---
    for i, prop in enumerate(("contrast", "homogeneity")):
        node_col = f"mean_{prop}"
        edge_col = f"mean_{prop}"
        if node_col in node_df.columns and edge_col in edge_feat_cols:
            node_mean_a = node_df[node_col].values[ids_a]
            node_mean_b = node_df[node_col].values[ids_b]
            node_avg = (node_mean_a + node_mean_b) / 2.0
            edge_val = merged_edge_df[edge_col].fillna(0.0).values
            relational[:, 6 + i] = (edge_val - node_avg).astype(np.float32)

    return relational


class GraphDataset(Dataset):
    def __init__(
        self,
        feat_list: list,
        edge_list: list,
        clinical_data: pd.DataFrame,
        edge_feat_list: list = None,
        transform=None,
        pre_transform=None,
    ):
        super().__init__(None, transform, pre_transform)

        self.feat_list = feat_list
        self.edge_list = edge_list
        self.edge_feat_list = edge_feat_list
        self.clinical_data = clinical_data

    @property
    def processed_file_names(self):
        return (self.feat_list, self.edge_list)

    def len(self):
        return len(self.processed_file_names[0])

    def get(self, idx):
        feat_path, edge_path = self.feat_list[idx], self.edge_list[idx]
        sample_id = os.path.basename(os.path.dirname(feat_path))

        try:
            label = self.clinical_data.loc[sample_id, "label"]

            # Read full node CSV (need metadata for relational edge features).
            # Step 02 writes it without an index, and its first column is
            # 'probability', a node feature: index_col=0 would drop it and
            # give 95 features instead of 96. Drop only a spurious pandas
            # index column, if a CSV carries one.
            node_df = pd.read_csv(feat_path)
            node_df = node_df.drop(
                columns=[c for c in node_df.columns if c.startswith("Unnamed: ")]
            )

            # Node features for the graph (drop metadata columns)
            meta_cols = [
                "center_X", "center_Y", "center_X_micron",
                "center_Y_micron", "cell_id", "row_id",
            ]
            feat_cols_node = [c for c in node_df.columns if c not in meta_cols]
            feats = torch.from_numpy(
                node_df[feat_cols_node].to_numpy(dtype=np.float32)
            )
            feats = torch.nan_to_num(feats, nan=0.0)

            # Read only needed columns from edge file
            edges_df = pd.read_csv(
                edge_path, usecols=["row_id_1", "row_id_2", "distance"]
            )
            edges = torch.from_numpy(
                edges_df[["row_id_1", "row_id_2"]].to_numpy(dtype=np.float32)
            ).T.to(torch.int64)
            distance = edges_df[["distance"]].to_numpy(dtype=np.float32)

            # Load image-derived edge features if available
            edge_feat_path = (
                self.edge_feat_list[idx] if self.edge_feat_list else None
            )
            if edge_feat_path is not None and os.path.exists(edge_feat_path):
                edge_feat_df = pd.read_csv(edge_feat_path)
                feat_cols = [
                    c for c in edge_feat_df.columns
                    if c not in ("row_id_1", "row_id_2")
                ]
                # Left-join on (row_id_1, row_id_2) so that edges with
                # no extracted features (skipped due to degenerate
                # geometry) get zero-filled instead of causing a shape
                # mismatch.
                merged = edges_df[["row_id_1", "row_id_2"]].merge(
                    edge_feat_df,
                    on=["row_id_1", "row_id_2"],
                    how="left",
                )
                edge_feat_vals = (
                    merged[feat_cols].fillna(0.0).to_numpy(dtype=np.float32)
                )

                # --- Compute 8 relational features from node data ---
                relational = _compute_relational_edge_features(
                    node_df, edges_df, merged, feat_cols,
                )

                # Concatenate: distance (E,1) + 66 edge feats + 8 relational
                edge_attr = np.hstack([
                    distance, edge_feat_vals, relational,
                ])
            else:
                edge_attr = distance

            edge_features = torch.from_numpy(edge_attr)

            graph = Data(
                x=feats,
                edge_index=edges,
                edge_attr=edge_features,
                sample_id=sample_id,
                label=label,
            )

            return graph

        except Exception as e:
            print(f"Error processing graph {idx}: {e}")
            return None


def _save_dataset_wrapper(args):
    """Wrapper for pool.imap — unpacks a single tuple argument."""
    idx, feat_path, edge_path, edge_feat_path, clinical_data, output_path = args
    return save_dataset(idx, feat_path, edge_path, edge_feat_path,
                        clinical_data=clinical_data, output_path=output_path)


def save_dataset(idx, feat_path, edge_path, edge_feat_path=None, clinical_data=None, output_path=None):
    assert os.path.basename(feat_path).replace("features_20x", "") == os.path.basename(
        edge_path
    ).replace("edges", "")

    try:
        data = GraphDataset(
            [feat_path],
            [edge_path],
            clinical_data,
            edge_feat_list=[edge_feat_path] if edge_feat_path else None,
        )
        graph = data[0]

        if not graph:
            return None

        tile_name = os.path.basename(edge_path).replace("_edges.csv", "")
        # Extract x,y from tile name (e.g. "tile_18_x=533_y=533_mpp=0.5")
        # to produce "{sample_id}_x{X}_y{Y}.pt" matching existing convention
        m = re.search(r'x=(\d+)_y=(\d+)', tile_name)
        if m:
            graph_name = f"{graph.sample_id}_x{m.group(1)}_y{m.group(2)}.pt"
        else:
            graph_name = f"{graph.sample_id}_{tile_name}.pt"
        graph_path = os.path.join(output_path, graph_name)

        # Skip if already exists
        if os.path.exists(graph_path):
            return {
                "graph_path": graph_path,
                "sample_id": graph.sample_id,
                "label": graph.label,
            }

        # Save the graph
        torch.save(graph, graph_path)

        return {
            "graph_path": graph_path,
            "sample_id": graph.sample_id,
            "label": graph.label,
        }

    except Exception as e:
        print(f"Error processing {feat_path}: {e}")
        return None


def main(
    feat_path: str,
    edge_path: str,
    clinical_data_path: str,
    output_path: str,
    edge_feat_path: str = None,
    shard_index: int = 0,
    num_shards: int = 1,
):
    os.makedirs(output_path, exist_ok=True)

    edge_folders = sorted(glob.glob(os.path.join(edge_path, "*/")))
    print(len(edge_folders), "patient folders found")

    edge_paths = []
    for edge_folder in edge_folders:
        edge_paths.extend(sorted(glob.glob(os.path.join(edge_folder, "*.csv"))))
    edge_paths.sort()

    # Build feature paths: for each edge CSV, find the corresponding feature
    # CSV under feat_path by matching patient folder and replacing the filename
    # suffix (_edges.csv -> _features_20x.csv).
    feat_paths = []
    for ep in edge_paths:
        patient_name = os.path.basename(os.path.dirname(ep))
        feat_name = os.path.basename(ep).replace("_edges.csv", "_features_20x.csv")
        feat_paths.append(os.path.join(feat_path, patient_name, feat_name))

    # Derive edge feature paths (from 03b) if the directory was provided
    if edge_feat_path is not None:
        edge_feat_paths = []
        for ep in edge_paths:
            patient_name = os.path.basename(os.path.dirname(ep))
            ef_name = os.path.basename(ep).replace("_edges.csv", "_edge_features_20x.csv")
            edge_feat_paths.append(os.path.join(edge_feat_path, patient_name, ef_name))
    else:
        edge_feat_paths = [None] * len(edge_paths)

    print(f"{len(feat_paths)} feature files, {len(edge_paths)} edge files")
    if len(edge_paths) == 0:
        print("ERROR: No edge CSV files found. All tiles may have been skipped "
              "during graph construction (e.g. fewer than 10 detected cells). "
              "Check Step 3 output and consider using tiles with more cells.")
        sys.exit(1)
    assert len(feat_paths) == len(edge_paths)

    # Apply sharding if requested
    if num_shards > 1:
        feat_paths = feat_paths[shard_index::num_shards]
        edge_paths = edge_paths[shard_index::num_shards]
        edge_feat_paths = edge_feat_paths[shard_index::num_shards]
        print(f"Shard {shard_index}/{num_shards}: processing {len(edge_paths)} graphs")

    print(feat_paths[0], edge_paths[0])

    # Load clinical data once
    print("Loading clinical data...")
    clinical_csv_path = os.path.join(clinical_data_path, "sample_labels.csv")
    clinical_data = pd.read_csv(clinical_csv_path).set_index("sample_id")

    # Determine number of processes
    num_processes = max(1, int(mp.cpu_count() * 0.75))
    print(f"Using {num_processes} processes for parallel processing")

    # Process graphs in parallel
    print(f"Processing {len(edge_paths)} graphs...")

    with mp.Pool(processes=num_processes) as pool:
        args_list = [
            (i, feat_paths[i], edge_paths[i], edge_feat_paths[i],
             clinical_data, output_path)
            for i in range(len(edge_paths))
        ]

        results = list(
            tqdm(
                pool.imap_unordered(_save_dataset_wrapper, args_list),
                total=len(edge_paths),
                desc="Building graphs",
            )
        )

    # Filter out None results
    rows_list = [r for r in results if r is not None]

    print(f"Processed {len(rows_list)} graphs successfully")

    # Create and save the DataFrame
    df = pd.DataFrame(rows_list)
    if num_shards > 1:
        csv_save_path = os.path.join(output_path, f"sample_labels_rich_shard{shard_index}.csv")
    else:
        csv_save_path = os.path.join(output_path, "sample_labels_rich.csv")
    df.to_csv(csv_save_path, index=False)
    print(f"Results saved to {csv_save_path}")


if __name__ == "__main__":
    fire.Fire(main)
