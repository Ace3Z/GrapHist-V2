# Edge feature extraction for cell graphs.
#
# python 03b_edge_feature_extraction.py \
#     --input_path /path/to/raw_images \
#     --seg_path /path/to/segmentation_output \
#     --graph_path /path/to/graph_csvs \
#     --output_path /path/to/edge_features_output \
#     --num_gpus 4

import os
import glob
import fire
import numpy as np

# Ensure CuPy kernel cache goes to a writable location (must be set before
# importing cupy so spawned workers also pick it up).
os.environ.setdefault("CUPY_CACHE_DIR", os.path.join(os.environ.get(
    "SCRATCH", "/tmp"), ".cupy_cache"))

print(f"[03b] HOME={os.environ.get('HOME')}  CUPY_CACHE_DIR={os.environ.get('CUPY_CACHE_DIR')}")

import cupy as cp
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm

from utils import read_image, coords_to_roi, compute_edge_box
from features import compute_region_features, pack_features_to_dict
from gpu_helpers import resolve_num_gpus

MORPH_PROPERTIES_EDGE = (
    "axis_major_length",
    "axis_minor_length",
    "area",
    "perimeter",
)


# ---------------------------------------------------------------------------
# Crop an oriented rectangle from the image
# ---------------------------------------------------------------------------

def crop_oriented_box(img, corners, out_height, out_width):
    """
    Crop an axis-aligned version of the oriented rectangle defined by
    *corners* from *img* using an affine warp.

    This uses bilinear interpolation on the GPU via CuPy scatter/gather.

    Args:
        img:        CuPy array [H, W, 3] uint8.
        corners:    numpy (4, 2) — oriented rectangle corners (row, col),
                    ordered as returned by ``compute_edge_box``.
        out_height: int — desired output height in pixels.
        out_width:  int — desired output width in pixels.

    Returns:
        CuPy array [out_height, out_width, 3] uint8 — the warped crop.
    """
    # corners order: BL, BR, TR, TL  (bottom-left first, CCW)
    # Map output pixel (oy, ox) to input coordinates via bilinear mixing
    # of the four corners.
    c = corners.astype(np.float64)  # (4, 2) — (row, col)

    # Parametrise: s in [0,1] along width, t in [0,1] along height
    # corner 0 = (t=0, s=0), 1 = (t=0, s=1), 2 = (t=1, s=1), 3 = (t=1, s=0)
    oy = cp.arange(out_height, dtype=cp.float64)
    ox = cp.arange(out_width, dtype=cp.float64)
    grid_t, grid_s = cp.meshgrid(
        oy / max(out_height - 1, 1),
        ox / max(out_width - 1, 1),
        indexing="ij",
    )

    # Bilinear interpolation of corner coordinates
    row_map = (
        (1 - grid_t) * (1 - grid_s) * c[0, 0]
        + (1 - grid_t) * grid_s * c[1, 0]
        + grid_t * grid_s * c[2, 0]
        + grid_t * (1 - grid_s) * c[3, 0]
    )
    col_map = (
        (1 - grid_t) * (1 - grid_s) * c[0, 1]
        + (1 - grid_t) * grid_s * c[1, 1]
        + grid_t * grid_s * c[2, 1]
        + grid_t * (1 - grid_s) * c[3, 1]
    )

    H, W = img.shape[:2]

    # Clamp to image bounds
    row_map = cp.clip(row_map, 0, H - 1)
    col_map = cp.clip(col_map, 0, W - 1)

    # Nearest-neighbour sampling (fast; bilinear could be added if needed)
    r_idx = cp.rint(row_map).astype(cp.int64)
    c_idx = cp.rint(col_map).astype(cp.int64)

    crop = img[r_idx, c_idx, :]
    return crop


# ---------------------------------------------------------------------------
# Edge-specific feature computation (66 features)
# ---------------------------------------------------------------------------

def compute_edge_region_features(curr_img, curr_seg_mask, img_mpp):
    """
    Compute the 66-dimensional feature vector for an edge region.

    Delegates to the shared ``compute_region_features`` /
    ``pack_features_to_dict`` from ``02_cell_feature_extraction`` with
    Fourier descriptors disabled and a reduced morphological property set.

    Compared to the 96-feature cell pipeline, this drops:
    - Fourier shape descriptors (25), degenerate for rectangular masks
    - 4 morphological features (orientation, eccentricity, solidity, extent),
      constant or redundant for rectangles
    - Detection probability (1), redundant with node features

    That leaves 18 colour + 36 GLCM + 6 grayscale + 6 morphological = 66. The
    morphological group keeps area, perimeter and both axis lengths, and
    circularity and elongation are still derived from them.

    Note: the 8 proposed new relational edge features (edge direction vector,
    endpoint cell size ratio, color/texture contrast between edge and nodes)
    are computed in ``04_save_dataset.py`` where both node and edge CSVs are
    available.

    Args:
        curr_img:       CuPy array [H, W, 3] uint8 — the cropped RGB image.
        curr_seg_mask:  CuPy array [H, W] int32 — binary mask (all ones for
                        edge regions).
        img_mpp:        float — microns per pixel.

    Returns:
        measurements: dict mapping feature name -> float value (66 entries).
    """
    gpu_feature_vector, fourier_sizes, props = compute_region_features(
        curr_img, curr_seg_mask, img_mpp,
        morph_properties=MORPH_PROPERTIES_EDGE,
        polygon_vertices=None,
    )
    return pack_features_to_dict(
        gpu_feature_vector, fourier_sizes, props, img_mpp,
        probability=None,
    )


# ---------------------------------------------------------------------------
# Per-edge feature extraction
# ---------------------------------------------------------------------------

def get_edge_features(
    img,
    seg_coords,
    img_mpp,
    cell_id_a,
    cell_id_b,
    seg,
    edge_box_mode="partial",
):
    """
    Extract 66 image-derived features for a single edge.

    Args:
        img:         CuPy array [H, W, 3] uint8 — full image on GPU.
        seg_coords:  numpy array (N_cells, 2, 32) — StarDist polygon coords.
        img_mpp:     float — microns per pixel.
        cell_id_a:   int — 0-based row index of cell A in the features CSV
                     (= cell_id - 1 for 1-based segmentation IDs).
        cell_id_b:   int — 0-based row index of cell B.
        seg:         CuPy array [H, W] int16 — segmentation mask on GPU.

    Returns:
        dict mapping feature name -> float value (66 entries), or None on
        failure.
    """

    # --- Retrieve cell polygons and centres ---
    polygon_a = seg_coords[cell_id_a].T.copy()  # (32, 2) numpy
    polygon_b = seg_coords[cell_id_b].T.copy()

    # Cell centres from the segmentation mask (median of occupied pixels)
    seg_id_a = cell_id_a + 1  # 1-based segmentation label
    seg_id_b = cell_id_b + 1

    where_a_r, where_a_c = cp.where(seg == seg_id_a)
    where_b_r, where_b_c = cp.where(seg == seg_id_b)

    if where_a_r.size == 0 or where_b_r.size == 0:
        return None

    center_a = np.array([
        float(cp.median(where_a_r).get()),
        float(cp.median(where_a_c).get()),
    ])
    center_b = np.array([
        float(cp.median(where_b_r).get()),
        float(cp.median(where_b_c).get()),
    ])

    # --- Compute the oriented box ---
    try:
        box_center, width, height, d_hat, n_hat, corners = compute_edge_box(
            center_a, center_b, polygon_a, polygon_b,
            mode=edge_box_mode,
        )
    except ValueError:
        return None

    # Integer crop dimensions (at least 3×3)
    out_h = max(int(round(height)), 3)
    out_w = max(int(round(width)), 3)

    # --- Crop the oriented rectangle from the image ---
    crop = crop_oriented_box(img, corners, out_h, out_w)  # CuPy [H', W', 3]

    # Full rectangular mask (the whole crop is the ROI)
    mask = cp.ones((out_h, out_w), dtype=cp.int32)

    # --- Compute 66 features ---
    measurements = compute_edge_region_features(crop, mask, img_mpp)

    return measurements


# ---------------------------------------------------------------------------
# Per-image driver
# ---------------------------------------------------------------------------

def compute_edge_features_for_image(
    coords_path,
    probs_path,
    edges_path,
    input_path,
    output_path,
    patient_name,
    edge_box_mode="partial",
    show_progress=True,
):
    """
    Compute edge features for every edge in one image and save to CSV.
    """

    img_name = os.path.basename(coords_path).split("_coords")[0]
    img_folder = os.path.join(input_path, patient_name)
    img_path = os.path.join(img_folder, img_name + ".png")

    output_dir = os.path.join(output_path, patient_name)
    os.makedirs(output_dir, exist_ok=True)

    out_file = os.path.join(output_dir, img_name + "_edge_features_20x.csv")
    if os.path.exists(out_file):
        return

    # Load edges
    if not os.path.exists(edges_path):
        return
    edges_df = pd.read_csv(edges_path)
    if edges_df.empty:
        return

    # Load image
    img_np = read_image(img_path)
    if img_np is None:
        return

    img_mpp = 0.50
    img_dims = img_np.shape[0:2]
    resize_factor = 1

    seg_coords = np.load(coords_path) / resize_factor
    seg_np = coords_to_roi(seg_coords, img_dims)

    # Transfer to GPU
    img = cp.asarray(img_np)
    seg = cp.asarray(seg_np)

    all_edge_features = []
    n_skipped = 0

    edge_iter = edges_df.iterrows()
    if show_progress:
        edge_iter = tqdm(
            edge_iter, total=len(edges_df),
            desc=f"    Edges ({img_name})", leave=True,
        )

    for _, row in edge_iter:
        cell_a = int(row["row_id_1"])
        cell_b = int(row["row_id_2"])

        result = get_edge_features(
            img, seg_coords, img_mpp, cell_a, cell_b, seg,
            edge_box_mode=edge_box_mode,
        )

        if result is not None:
            result["row_id_1"] = cell_a
            result["row_id_2"] = cell_b
            all_edge_features.append(result)
        else:
            n_skipped += 1

    if n_skipped > 0:
        print(
            f"  {img_name}: skipped {n_skipped}/{len(edges_df)} edges "
            f"(degenerate geometry)"
        )

    if all_edge_features:
        df = pd.DataFrame(all_edge_features)
        # Move row_id columns to front
        id_cols = ["row_id_1", "row_id_2"]
        feat_cols = [c for c in df.columns if c not in id_cols]
        df = df[id_cols + feat_cols]
        df.to_csv(out_file, index=False)
    else:
        print(f"  {img_name}: no valid edge features extracted")


# ---------------------------------------------------------------------------
# Multi-GPU worker
# ---------------------------------------------------------------------------

def _gpu_worker(
    gpu_id,
    task_list,
    input_path,
    output_path,
    edge_box_mode,
    counter,
    total,
    lock,
):
    """
    Worker process: pins to *gpu_id* and processes all images in *task_list*.

    Args:
        gpu_id:        CUDA device index for this worker.
        task_list:     list of (coords_path, probs_path, edges_path, patient_name).
        input_path:    Root folder with raw images.
        output_path:   Where to write edge feature CSVs.
        edge_box_mode: Bounding box mode.
        counter:       multiprocessing.Value — shared progress counter.
        total:         int — total number of tasks across all workers.
        lock:          multiprocessing.Lock — for safe counter updates.
    """
    cp.cuda.Device(gpu_id).use()

    for coords_path, probs_path, edges_path, patient_name in task_list:
        compute_edge_features_for_image(
            coords_path,
            probs_path,
            edges_path,
            input_path,
            output_path,
            patient_name,
            edge_box_mode=edge_box_mode,
            show_progress=False,  # avoid tqdm clutter from multiple workers
        )

        # Free GPU memory between images
        cp.get_default_memory_pool().free_all_blocks()

        with lock:
            counter.value += 1
            done = counter.value
        if done % 50 == 0 or done == total:
            print(f"  [GPU {gpu_id}] Progress: {done}/{total} images")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(
    input_path: str,
    seg_path: str,
    graph_path: str,
    output_path: str,
    num_gpus: int = 0,
    edge_box_mode: str = "partial",
    shard_index: int = 0,
    num_shards: int = 1,
):
    """
    Extract 66 image-derived features for every edge in the cell graph.

    When ``num_gpus > 1``, the script spawns one worker process per GPU and
    distributes images across them for parallel processing.  When
    ``num_gpus`` is 0 (default), auto-detects available GPUs.  If only one
    GPU is available (or ``num_gpus == 1``), runs in single-GPU mode on
    device 0.

    Args:
        input_path:      Root folder with raw images (patient/image.png).
        seg_path:        Root folder with StarDist outputs (*_coords.npy,
                         *_probs.csv).
        graph_path:      Root folder with graph CSVs (*_edges.csv) from step 03.
        output_path:     Where to write the edge feature CSVs.
        num_gpus:        Number of GPUs to use.  0 means auto-detect all
                         available GPUs.
        edge_box_mode:   One of "exclusive", "partial", "full".  Controls how
                         far the oriented bounding box extends along the
                         centroid-connecting line (see ``compute_edge_box``).
    """
    num_gpus = resolve_num_gpus(num_gpus)

    # --- Collect all image tasks ---
    patient_folders = sorted(glob.glob(os.path.join(seg_path, "*")))
    all_tasks = []  # list of (coords_path, probs_path, edges_path, patient_name)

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
            all_tasks.append((coords_path, probs_path, edges_path, patient_name))

    print(f"Found {len(all_tasks)} images across {len(patient_folders)} patients")

    # --- Sharding: select only this shard's slice ---
    if num_shards > 1:
        all_tasks = all_tasks[shard_index::num_shards]
        print(f"Shard {shard_index}/{num_shards}: processing {len(all_tasks)} images")

    # --- Single-GPU mode ---
    if num_gpus <= 1:
        cp.cuda.Device(0).use()

        pbar = tqdm(all_tasks, desc="Edge features")
        for coords_path, probs_path, edges_path, patient_name in pbar:
            pbar.set_postfix_str(patient_name, refresh=False)

            compute_edge_features_for_image(
                coords_path,
                probs_path,
                edges_path,
                input_path,
                output_path,
                patient_name,
                edge_box_mode=edge_box_mode,
                show_progress=True,
            )

            cp.get_default_memory_pool().free_all_blocks()

        return

    # --- Multi-GPU mode ---
    mp.set_start_method("spawn", force=True)
    print(f"Launching {num_gpus} GPU workers")

    # Distribute tasks round-robin across GPUs
    gpu_tasks = [[] for _ in range(num_gpus)]
    for i, task in enumerate(all_tasks):
        gpu_tasks[i % num_gpus].append(task)

    for g in range(num_gpus):
        print(f"  GPU {g}: {len(gpu_tasks[g])} images")

    # Shared progress counter
    counter = mp.Value("i", 0)
    lock = mp.Lock()
    total = len(all_tasks)

    # Spawn workers
    processes = []
    for g in range(num_gpus):
        p = mp.Process(
            target=_gpu_worker,
            args=(
                g, gpu_tasks[g], input_path, output_path,
                edge_box_mode, counter, total, lock,
            ),
        )
        p.start()
        processes.append(p)

    # Wait for all workers
    for p in processes:
        p.join()

    # Check for failures
    failed = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed:
        print(f"ERROR: GPU workers {failed} failed")
        raise SystemExit(1)

    print(f"All {total} images processed across {num_gpus} GPUs")


if __name__ == "__main__":
    fire.Fire(main)
