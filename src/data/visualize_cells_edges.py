# Visualize cell polygons and edge oriented bounding boxes on tissue tiles.
#
# python src/data/visualize_cells_edges.py \
#     --input_path /path/to/images \
#     --seg_path /path/to/01_segmented_cells \
#     --graph_path /path/to/03_graphs \
#     --n_tiles 6 \
#     --seed 42 \
#     --output_path /path/to/output.png

import os
import glob
import argparse
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

# Re-use geometry and I/O from the data pipeline
import sys

sys.path.insert(0, os.path.dirname(__file__))
from utils import read_image, compute_edge_box


# ---------------------------------------------------------------------------
# Discover valid tiles (those with cells AND edges)
# ---------------------------------------------------------------------------

def discover_tiles(seg_path, graph_path, input_path):
    """Return a list of dicts with paths for tiles that have cells and edges."""
    tiles = []
    patient_folders = sorted(glob.glob(os.path.join(seg_path, "*")))

    for patient_folder in patient_folders:
        patient_name = os.path.basename(patient_folder)
        coords_paths = sorted(
            glob.glob(os.path.join(patient_folder, "*_coords.npy"))
        )

        for coords_path in coords_paths:
            img_name = os.path.basename(coords_path).split("_coords")[0]
            probs_path = coords_path.replace("_coords.npy", "_probs.csv")
            edges_path = os.path.join(
                graph_path, patient_name, img_name + "_edges.csv"
            )
            # Try common image extensions
            img_path = None
            for ext in [".png", ".tiff", ".tif", ".svs"]:
                candidate = os.path.join(
                    input_path, patient_name, img_name + ext
                )
                if os.path.exists(candidate):
                    img_path = candidate
                    break

            if img_path is None or not os.path.exists(edges_path):
                continue
            if not os.path.exists(probs_path):
                continue

            # Quick check: edges file must be non-empty
            try:
                edges_df = pd.read_csv(edges_path)
                if edges_df.empty:
                    continue
            except Exception:
                continue

            tiles.append(
                {
                    "patient": patient_name,
                    "img_name": img_name,
                    "img_path": img_path,
                    "coords_path": coords_path,
                    "edges_path": edges_path,
                }
            )
    return tiles


# ---------------------------------------------------------------------------
# Plot a single tile
# ---------------------------------------------------------------------------

def plot_tile(ax, tile_info, max_edges=50, line_width=1.5, edge_box_mode="partial"):
    """Draw cell polygons (blue), edge lines (yellow), edge boxes (red),
    and cell centroids (green) on the tile."""
    img = read_image(tile_info["img_path"])
    seg_coords = np.load(tile_info["coords_path"])  # (N, 2, 32)
    edges_df = pd.read_csv(tile_info["edges_path"])

    ax.imshow(img)

    n_cells = seg_coords.shape[0]

    # Pre-compute cell centres from polygon vertices (mean of 32 boundary pts)
    # This avoids needing a segmentation mask / GPU
    centroids = np.stack(
        [seg_coords[:, 0, :].mean(axis=1), seg_coords[:, 1, :].mean(axis=1)],
        axis=1,
    )  # (N, 2) as (row, col)

    # --- 1. Edge lines between centroids (yellow, ALL edges) ---
    for _, row in edges_df.iterrows():
        a, b = int(row["row_id_1"]), int(row["row_id_2"])
        if a >= n_cells or b >= n_cells:
            continue
        # centroids are (row, col) → plot as (col, row) = (x, y)
        ax.plot(
            [centroids[a, 1], centroids[b, 1]],
            [centroids[a, 0], centroids[b, 0]],
            color="yellow",
            linewidth=line_width * 0.6,
            linestyle="--",
            alpha=0.7,
        )

    # --- 2. Cell polygons (blue) ---
    cell_patches = []
    for i in range(n_cells):
        # seg_coords[i] is (2, 32) with [0]=row, [1]=col
        # matplotlib expects (x, y) = (col, row)
        polygon_xy = np.column_stack(
            [seg_coords[i][1], seg_coords[i][0]]
        )  # (32, 2) as (col, row)
        cell_patches.append(MplPolygon(polygon_xy, closed=True))

    cell_coll = PatchCollection(
        cell_patches,
        facecolor="none",
        edgecolor="blue",
        linewidths=line_width,
        alpha=0.8,
    )
    ax.add_collection(cell_coll)

    # --- 3. Edge oriented bounding boxes (red, transparent fill) ---
    # Subsample edges if there are too many
    if len(edges_df) > max_edges:
        edges_sample = edges_df.sample(n=max_edges, random_state=0)
    else:
        edges_sample = edges_df

    edge_patches = []
    for _, row in edges_sample.iterrows():
        a, b = int(row["row_id_1"]), int(row["row_id_2"])
        if a >= n_cells or b >= n_cells:
            continue

        polygon_a = seg_coords[a].T.copy()  # (32, 2) row,col
        polygon_b = seg_coords[b].T.copy()
        center_a = centroids[a]
        center_b = centroids[b]

        try:
            _, _, _, _, _, corners = compute_edge_box(
                center_a, center_b, polygon_a, polygon_b,
                mode=edge_box_mode,
            )
        except ValueError:
            continue

        # corners is (4, 2) in (row, col) → convert to (col, row) for mpl
        corners_xy = corners[:, ::-1]
        edge_patches.append(MplPolygon(corners_xy, closed=True))

    edge_coll = PatchCollection(
        edge_patches,
        facecolor="none",
        edgecolor="red",
        linewidths=line_width,
        alpha=0.9,
    )
    ax.add_collection(edge_coll)

    # --- 4. Cell centroids (green dots) ---
    ax.scatter(
        centroids[:, 1],  # x = col
        centroids[:, 0],  # y = row
        color="green",
        s=line_width * 2,
        linewidths=line_width * 2,
        zorder=5,
    )

    title = f"{tile_info['patient']}/{tile_info['img_name']}"
    ax.set_title(title, fontsize=7)
    ax.axis("off")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualize cell polygons and edge bounding boxes on tiles."
    )
    parser.add_argument(
        "--input_path", type=str, required=True, help="Root folder with images"
    )
    parser.add_argument(
        "--seg_path",
        type=str,
        required=True,
        help="Root folder with StarDist outputs (*_coords.npy)",
    )
    parser.add_argument(
        "--graph_path",
        type=str,
        required=True,
        help="Root folder with graph CSVs (*_edges.csv)",
    )
    parser.add_argument(
        "--n_tiles",
        type=int,
        default=6,
        help="Number of tiles to display (default: 6)",
    )
    parser.add_argument(
        "--max_edges",
        type=int,
        default=50,
        help="Max edges to draw per tile to avoid clutter (default: 50)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--edge_box_mode",
        type=str,
        default="partial",
        choices=["exclusive", "partial", "full"],
        help="Edge box extent: exclusive (gap only), partial (centroid to "
             "centroid), full (entire cell extent). Default: partial.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Save figure to file instead of displaying",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("Discovering tiles with cells and edges...")
    tiles = discover_tiles(args.seg_path, args.graph_path, args.input_path)
    print(f"Found {len(tiles)} valid tiles.")

    if len(tiles) == 0:
        print("No valid tiles found. Check your paths.")
        return

    n = min(args.n_tiles, len(tiles))
    sample = random.sample(tiles, n)

    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 6 * nrows), squeeze=False
    )

    for idx, tile_info in enumerate(sample):
        r, c = divmod(idx, ncols)
        print(f"  Plotting [{idx + 1}/{n}] {tile_info['patient']}/{tile_info['img_name']}")
        plot_tile(axes[r][c], tile_info, max_edges=args.max_edges,
                 edge_box_mode=args.edge_box_mode)

    # Hide unused axes
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")

    # Legend
    legend_handles = [
        mpatches.Patch(edgecolor="blue", facecolor="none", linewidth=1.5, label="Cell boundaries"),
        mpatches.Patch(edgecolor="red", facecolor="none", linewidth=1.5, label="Edge bounding boxes"),
        Line2D([0], [0], color="yellow", linewidth=1.2, linestyle="--", label="Graph edges"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="green", markersize=6, label="Cell centroids"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=10,
        frameon=True,
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        fig.savefig(args.output_path, dpi=200, bbox_inches="tight")
        print(f"Figure saved to {args.output_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
