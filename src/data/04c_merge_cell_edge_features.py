# Inject image + relational edge features into existing cell-level graphs.
#
# python 04c_merge_cell_edge_features.py \
#     --graph_dir /.../rgb_new_graph_dataset_super \
#     --edges_dir /.../rgb_edges \
#     --node_feat_dir /.../rgb_features_20x \
#     --edge_feat_dir /.../rgb_edge_features_20x/all \
#     --output_dir /.../rgb_new_graph_dataset_with_edge_features_super \
#     --node_suffix _features_20x \
#     --edgefeat_suffix _edge_features_20x \
#     --limit 5 # test on a handful first; 0 = all

import os
import glob
import fire
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from functools import partial
from multiprocessing import Pool
from torch_geometric.data import Data


# --- verbatim from 04_save_dataset.py so the relational features match exactly ---
def _compute_relational_edge_features(node_df, edges_df, merged_edge_df, edge_feat_cols):
    E = len(edges_df)
    relational = np.zeros((E, 8), dtype=np.float32)
    ids_a = edges_df["row_id_1"].values
    ids_b = edges_df["row_id_2"].values

    if "center_X" in node_df.columns and "center_Y" in node_df.columns:
        cx = node_df["center_X"].values
        cy = node_df["center_Y"].values
        dx = cx[ids_b] - cx[ids_a]
        dy = cy[ids_b] - cy[ids_a]
        theta = np.arctan2(dy, dx)
        relational[:, 0] = np.cos(2 * theta).astype(np.float32)
        relational[:, 1] = np.sin(2 * theta).astype(np.float32)

    if "area" in node_df.columns:
        area = node_df["area"].values
        area_a = area[ids_a]
        area_b = area[ids_b]
        max_area = np.maximum(area_a, area_b)
        min_area = np.minimum(area_a, area_b)
        safe_max = np.where(max_area > 0, max_area, 1.0)
        relational[:, 2] = (min_area / safe_max).astype(np.float32)

    for i, ch in enumerate(("R", "G", "B")):
        node_col = f"mean_intensity_{ch}"
        edge_col = f"mean_intensity_{ch}"
        if node_col in node_df.columns and edge_col in edge_feat_cols:
            node_mean_a = node_df[node_col].values[ids_a]
            node_mean_b = node_df[node_col].values[ids_b]
            node_avg = (node_mean_a + node_mean_b) / 2.0
            edge_val = merged_edge_df[edge_col].fillna(0.0).values
            relational[:, 3 + i] = (edge_val - node_avg).astype(np.float32)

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


def _merge_one(pt_path, edges_dir, node_feat_dir, edge_feat_dir, output_dir,
               node_suffix, edgefeat_suffix, expected_dim, file_prefix):
    out_path = os.path.join(output_dir, os.path.basename(pt_path))
    if os.path.exists(out_path):
        return ("skip", pt_path)
    try:
        g = torch.load(pt_path, weights_only=False)
        sid = g.sample_id
        edges_path = os.path.join(edges_dir, file_prefix + sid + "_edges.csv")
        node_path = os.path.join(node_feat_dir, file_prefix + sid + node_suffix + ".csv")
        efeat_path = os.path.join(edge_feat_dir, file_prefix + sid + edgefeat_suffix + ".csv")

        if not os.path.exists(edges_path):
            return ("missing_edges", sid)
        if not os.path.exists(node_path):
            return ("missing_node", sid)
        if not os.path.exists(efeat_path):
            return ("missing_edgefeat", sid)

        edges_df = pd.read_csv(edges_path, usecols=["row_id_1", "row_id_2", "distance"])
        E = g.edge_index.size(1)
        if len(edges_df) != E:
            return ("edge_count_mismatch", f"{sid}:{len(edges_df)}vs{E}")

        # Guarantee the existing edge order matches the edges CSV (so the injected
        # per-edge features align to edge_index): compare the distance columns.
        dist_g = g.edge_attr[:, 0].numpy().astype(np.float64)
        dist_c = edges_df["distance"].values.astype(np.float64)
        if not np.allclose(dist_g, dist_c, rtol=1e-3, atol=1e-3):
            return ("edge_order_mismatch", sid)

        node_df = pd.read_csv(node_path, index_col=0)
        efeat_df = pd.read_csv(efeat_path)
        feat_cols = [c for c in efeat_df.columns if c not in ("row_id_1", "row_id_2")]
        merged = edges_df[["row_id_1", "row_id_2"]].merge(
            efeat_df, on=["row_id_1", "row_id_2"], how="left"
        )
        img_vals = merged[feat_cols].fillna(0.0).to_numpy(np.float32)          # (E, 66)
        relational = _compute_relational_edge_features(node_df, edges_df, merged, feat_cols)  # (E, 8)
        dist_col = g.edge_attr.numpy().astype(np.float32)                       # (E, 1)

        edge_attr = np.hstack([dist_col, img_vals, relational]).astype(np.float32)
        if edge_attr.shape[1] != expected_dim:
            return ("dim_mismatch", f"{sid}:{edge_attr.shape[1]}!={expected_dim}")

        new = Data(
            x=g.x,
            edge_index=g.edge_index,
            edge_attr=torch.from_numpy(edge_attr),
            label=g.labels,          # per-node labels, under the name generate_embs reads
            sample_id=sid,
        )
        torch.save(new, out_path)
        return ("ok", edge_attr.shape[1])
    except Exception as e:  # noqa: BLE001
        return ("error", f"{os.path.basename(pt_path)}: {e}")


def main(graph_dir, edges_dir, node_feat_dir, edge_feat_dir, output_dir,
         node_suffix="_features_20x", edgefeat_suffix="_edge_features_20x",
         file_prefix="", expected_dim=75, limit=0, num_workers=8):
    pts = sorted(glob.glob(os.path.join(graph_dir, "**", "*.pt"), recursive=True))
    if limit:
        pts = pts[:limit]
    os.makedirs(output_dir, exist_ok=True)
    print(f"Merging {len(pts)} graphs from {graph_dir}")
    print(f"  edges={edges_dir}\n  node={node_feat_dir}\n  edgefeat={edge_feat_dir}")
    print(f"  -> {output_dir}  (expected edge_attr dim={expected_dim})")

    work = partial(_merge_one, edges_dir=edges_dir, node_feat_dir=node_feat_dir,
                   edge_feat_dir=edge_feat_dir, output_dir=output_dir,
                   node_suffix=node_suffix, edgefeat_suffix=edgefeat_suffix,
                   expected_dim=expected_dim, file_prefix=file_prefix)

    if num_workers > 1 and len(pts) > 1:
        with Pool(num_workers) as pool:
            results = list(tqdm(pool.imap_unordered(work, pts, chunksize=16), total=len(pts)))
    else:
        results = [work(p) for p in tqdm(pts)]

    tally = {}
    problems = []
    for status, info in results:
        tally[status] = tally.get(status, 0) + 1
        if status not in ("ok", "skip"):
            problems.append((status, info))
    print("\n===== SUMMARY =====")
    for k, v in sorted(tally.items()):
        print(f"  {k}: {v}")
    if problems:
        print("First problems:")
        for s, i in problems[:10]:
            print(f"  {s}: {i}")
    print("===================")


if __name__ == "__main__":
    fire.Fire(main)
