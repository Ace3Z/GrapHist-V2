import os
import glob
import fire
import numpy as np

# Ensure CuPy kernel cache goes to a writable location (must be set before
# importing cupy so spawned workers also pick it up).
os.environ.setdefault("CUPY_CACHE_DIR", os.path.join(os.environ.get(
    "SCRATCH", "/tmp"), ".cupy_cache"))

print(f"[02] HOME={os.environ.get('HOME')}  CUPY_CACHE_DIR={os.environ.get('CUPY_CACHE_DIR')}")

import cupy as cp
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from utils import read_image, coords_to_roi
from features import compute_region_features, pack_features_to_dict
from gpu_helpers import resolve_num_gpus

MORPH_PROPERTIES_CELL = (
    "orientation",
    "axis_major_length",
    "axis_minor_length",
    "eccentricity",
    "area",
    "perimeter",
    "solidity",
    "extent",
)


def get_cell_features(
    img,
    seg,
    probs,
    seg_coords,
    img_mpp,
    numpy_x,
    numpy_y,
    cell_id,
):
    """Extract all features for a single cell using GPU acceleration."""

    # Skip background
    if cell_id == 0:
        return None

    # Bounding box coordinates
    where_rows, where_cols = cp.where(seg == cell_id)
    coord_stats = cp.concatenate([
        cp.median(where_rows).reshape(1),
        cp.median(where_cols).reshape(1),
        cp.min(where_rows).reshape(1),
        cp.min(where_cols).reshape(1),
        cp.max(where_rows).reshape(1),
        cp.max(where_cols).reshape(1)
    ]).get()

    center_x = float(coord_stats[0]) + numpy_x
    center_y = float(coord_stats[1]) + numpy_y
    min_r, min_c = int(coord_stats[2]), int(coord_stats[3])
    max_r, max_c = int(coord_stats[4]), int(coord_stats[5])

    curr_img = img[min_r : max_r + 1, min_c : max_c + 1, :]
    curr_seg_mask = (seg[min_r : max_r + 1, min_c : max_c + 1] == cell_id).astype(
        cp.int32
    )

    # Polygon vertices for Fourier descriptors
    polygon_vertices = cp.asarray(seg_coords[cell_id - 1].T)  # (32, 2)

    # Compute the 96 features
    gpu_feature_vector, fourier_sizes, props = compute_region_features(
        curr_img, curr_seg_mask, img_mpp,
        morph_properties=MORPH_PROPERTIES_CELL,
        polygon_vertices=polygon_vertices,
    )

    # Probability
    prob_val = probs.loc[cell_id - 1]
    probability = prob_val.iloc[0] if hasattr(prob_val, "iloc") else float(prob_val)

    # Pack into named dict
    measurements_dict = pack_features_to_dict(
        gpu_feature_vector, fourier_sizes, props, img_mpp, probability,
    )

    # Add cell-specific metadata (not part of the 96 features)
    measurements_dict["center_X"] = center_x
    measurements_dict["center_Y"] = center_y
    measurements_dict["center_X_micron"] = center_x * img_mpp
    measurements_dict["center_Y_micron"] = center_y * img_mpp

    return measurements_dict


def compute_cell_features(
    coords_path: str,
    probs_path: str,
    input_path: str,
    output_path: str,
    patient_name: str
) -> None:
    """
    Returns cell level descriptors of morphology, texture, and intensity in csv format.
    """

    img_name = os.path.basename(coords_path).split("_coords")[0]
    img_folder = os.path.join(input_path, patient_name)
    img_path = os.path.join(img_folder, img_name + ".png")

    output_dir = os.path.join(output_path, patient_name)
    os.makedirs(output_dir, exist_ok=True)

    feature_file = os.path.join(output_dir, img_name + "_features_20x.csv")
    if os.path.exists(feature_file):
        return

    img_np = read_image(img_path)

    # Variables for 20x images
    img_mpp = 0.50
    img_dims = img_np.shape[0:2]
    resize_factor = 1

    seg_coords = np.load(coords_path) / resize_factor
    seg_np = coords_to_roi(seg_coords, img_dims)
    probs = pd.read_csv(probs_path)

    # Transfer image and segmentation mask to GPU once
    img = cp.asarray(img_np)
    seg = cp.asarray(seg_np)

    numpy_x, numpy_y = 0, 0

    unique_ids = cp.asnumpy(cp.unique(seg))

    all_measurements = []
    for cell_id in unique_ids:
        result = get_cell_features(
            img, seg, probs, seg_coords, img_mpp, numpy_x, numpy_y, int(cell_id)
        )
        if result is not None:
            all_measurements.append(result)

    if all_measurements:
        all_measurements_df = pd.DataFrame(all_measurements)
        all_measurements_df.to_csv(feature_file, index=False)
    else:
        print(f"No valid detections found for {img_name}")
        return


# ---------------------------------------------------------------------------
# Multi-GPU worker
# ---------------------------------------------------------------------------

def _gpu_worker(
    gpu_id,
    task_list,
    input_path,
    output_path,
    counter,
    total,
    lock,
):
    """
    Worker process: pins to *gpu_id* and processes all images in *task_list*.
    """
    cp.cuda.Device(gpu_id).use()

    for coords_path, patient_name in task_list:
        probs_path = coords_path.replace("_coords.npy", "_probs.csv")

        compute_cell_features(
            coords_path,
            probs_path,
            input_path,
            output_path,
            patient_name,
        )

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
    output_path: str,
    num_gpus: int = 0,
):
    """
    Extract 96 cell-level features for every detected nucleus.

    When ``num_gpus > 1``, spawns one worker per GPU and distributes images
    across them.  ``num_gpus == 0`` (default) auto-detects all available GPUs.

    Args:
        input_path:  Root folder with raw images (patient/image.png).
        seg_path:    Root folder with StarDist outputs (*_coords.npy, *_probs.csv).
        output_path: Where to write per-image feature CSVs.
        num_gpus:    Number of GPUs.  0 = auto-detect all available.
    """
    num_gpus = resolve_num_gpus(num_gpus)

    # --- Collect all tasks ---
    patient_folders = sorted(glob.glob(os.path.join(seg_path, "*")))
    all_tasks = []  # (coords_path, patient_name)

    for patient_folder in patient_folders:
        patient_name = os.path.basename(patient_folder)
        coords_paths = sorted(glob.glob(os.path.join(patient_folder, "*_coords.npy")))
        for coords_path in coords_paths:
            all_tasks.append((coords_path, patient_name))

    print(f"Found {len(all_tasks)} images across {len(patient_folders)} patients")

    # --- Single-GPU mode ---
    if num_gpus <= 1:
        cp.cuda.Device(0).use()

        pbar = tqdm(all_tasks, desc="Cell features")
        for coords_path, patient_name in pbar:
            pbar.set_postfix_str(patient_name, refresh=False)
            probs_path = coords_path.replace("_coords.npy", "_probs.csv")

            compute_cell_features(
                coords_path,
                probs_path,
                input_path,
                output_path,
                patient_name,
            )

            cp.get_default_memory_pool().free_all_blocks()

        return

    # --- Multi-GPU mode ---
    mp.set_start_method("spawn", force=True)
    print(f"Launching {num_gpus} GPU workers")

    gpu_tasks = [[] for _ in range(num_gpus)]
    for i, task in enumerate(all_tasks):
        gpu_tasks[i % num_gpus].append(task)

    for g in range(num_gpus):
        print(f"  GPU {g}: {len(gpu_tasks[g])} images")

    counter = mp.Value("i", 0)
    lock = mp.Lock()
    total = len(all_tasks)

    processes = []
    for g in range(num_gpus):
        p = mp.Process(
            target=_gpu_worker,
            args=(g, gpu_tasks[g], input_path, output_path, counter, total, lock),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    failed = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed:
        print(f"ERROR: GPU workers {failed} failed")
        raise SystemExit(1)

    print(f"All {total} images processed across {num_gpus} GPUs")


if __name__ == "__main__":
    fire.Fire(main)
