# Run CellViT (Hörst et al. 2023, arXiv:2306.15350) per-cell type prediction on a
# directory of H&E images. Targets microscopy-patch cohorts such as BACH (.tif,
# 2048x1536, MPP=0.42), bypassing CellViT's WSI-only PatchedWSIInference.
#
# Per image: resample to --target_mpp, reflect-pad to a multiple of --patch_size,
# tile with overlap, forward through CellViT256, lift patch-local centroids to
# global coords, NMS-dedupe at --nms_radius_um, rescale to source pixels, and write
# <img>_pseudolabels.csv with columns centroid_x_px,centroid_y_px,cell_type,type_prob.
#
# cell_type uses PanNuke's codes: 0=Background, 1=Neoplastic, 2=Inflammatory,
# 3=Connective, 4=Dead, 5=Epithelial.

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree


def _warn(context: str, expected, got, fallback) -> None:
    print(
        f"[WARN] {context}: expected={expected}, got={got}, fallback={fallback}",
        flush=True,
    )


def _bootstrap_cellvit_imports(cellvit_repo_root: str):
    """Add the upstream CellViT repository to ``sys.path`` so we can
    import its model + post-processing helpers without vendoring all the
    glue. Path must point at the repository root containing the
    ``models/`` and ``cell_segmentation/`` subdirs.
    """
    cellvit_repo_root = os.path.abspath(cellvit_repo_root)
    if not os.path.isdir(os.path.join(cellvit_repo_root, "models")):
        raise FileNotFoundError(
            f"CellViT repo not found at {cellvit_repo_root}; "
            "clone https://github.com/TIO-IKIM/CellViT and pass --cellvit_repo."
        )
    if cellvit_repo_root not in sys.path:
        sys.path.insert(0, cellvit_repo_root)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Directory of .tif/.png H&E images (recursively globbed) "
        "OR a single image file.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to CellViT-256-x40.pth (or another CellViT-256 checkpoint).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output directory; per-image CSVs are written as "
        "<output_path>/<image_stem>_pseudolabels.csv .",
    )
    parser.add_argument(
        "--cellvit_repo",
        type=str,
        required=True,
        help="Path to the cloned TIO-IKIM/CellViT repository root.",
    )
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Patches per encoder forward.")
    parser.add_argument("--source_mpp", type=float, required=True,
                        help="Microns per pixel of input images "
                        "(BACH=0.42, PanNuke 20x=0.5, PanNuke 40x=0.25).")
    parser.add_argument("--target_mpp", type=float, default=0.25,
                        help="Resample to this MPP before CellViT inference. "
                        "Default 0.25 matches CellViT-x40 training resolution.")
    parser.add_argument("--patch_size", type=int, default=256,
                        help="Tile side at target MPP. CellViT-256 was "
                        "trained on 256x256.")
    parser.add_argument("--overlap_px", type=int, default=64,
                        help="Overlap between adjacent tiles at target MPP.")
    parser.add_argument("--nms_radius_um", type=float, default=6.0,
                        help="Centroid-NMS radius in micrometres for "
                        "cross-tile deduplication.")
    parser.add_argument("--magnification", type=int, default=40, choices=[20, 40],
                        help="Magnification flag for "
                        "CellViT.calculate_instance_map.")
    parser.add_argument("--num_nuclei_classes", type=int, default=6,
                        help="6 = PanNuke (background + 5 cell types).")
    parser.add_argument("--num_tissue_classes", type=int, default=19,
                        help="19 = PanNuke tissue taxonomy used in pretraining.")
    parser.add_argument("--max_images", type=int, default=None,
                        help="Smoke-test cap.")
    parser.add_argument(
        "--image_glob",
        type=str,
        default="**/*.tif",
        help="Glob pattern relative to input_path when input_path is a directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def discover_images(input_path: str, image_glob: str) -> list[str]:
    if os.path.isfile(input_path):
        return [input_path]
    paths = sorted(
        glob.glob(os.path.join(input_path, image_glob), recursive=True)
    )
    return paths


def load_cellvit(weights_path: str, num_nuclei_classes: int,
                 num_tissue_classes: int, device: str):
    """Build CellViT256, load weights (strict=False with WARNs)."""
    from models.segmentation.cell_segmentation.cellvit import CellViT256  # noqa

    model = CellViT256(
        model256_path="/dev/null",  # unused at inference; weights override
        num_nuclei_classes=num_nuclei_classes,
        num_tissue_classes=num_tissue_classes,
    )
    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        _warn("load_cellvit", expected="0 missing keys",
              got=f"{len(missing)} missing",
              fallback=f"first 3: {missing[:3]}")
    if unexpected:
        _warn("load_cellvit", expected="0 unexpected keys",
              got=f"{len(unexpected)} unexpected",
              fallback=f"first 3: {unexpected[:3]}")
    print(f"[INFO] loaded ckpt epoch={ck.get('epoch')}", flush=True)
    return model.to(device).eval()


def read_rgb_image(path: str) -> np.ndarray:
    """Load an image as HxWx3 uint8. Uses PIL (handles .tif, .png, .jpg)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def resample(img: np.ndarray, scale: float) -> np.ndarray:
    """Bilinear resample image by a scalar factor. scale>1 upsamples."""
    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    pil = Image.fromarray(img)
    pil = pil.resize((new_w, new_h), Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def pad_to_multiple(img: np.ndarray, multiple: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad H and W with reflection so each is a multiple of ``multiple``.
    Returns (padded_img, (pad_h, pad_w)) with the *bottom/right* pad amounts.
    """
    h, w = img.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return img, (pad_h, pad_w)


def tile_indices(h: int, w: int, patch: int, overlap: int) -> list[tuple[int, int]]:
    """Generate (y0, x0) origins for patches of size ``patch`` covering an
    HxW image with ``overlap`` px between adjacent patches. The final row
    and column are anchored to (H-patch, W-patch) so the whole image is
    covered."""
    stride = patch - overlap
    assert stride > 0
    ys = list(range(0, max(1, h - patch + 1), stride))
    if not ys or ys[-1] + patch < h:
        ys.append(max(0, h - patch))
    xs = list(range(0, max(1, w - patch + 1), stride))
    if not xs or xs[-1] + patch < w:
        xs.append(max(0, w - patch))
    return [(y, x) for y in ys for x in xs]


def img_to_normalized_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float32 3xHxW in [-1,1] using mean=std=0.5 (the
    CellViT default in cell_detection.py)."""
    t = torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 255.0
    t = (t - 0.5) / 0.5
    return t


def centroid_nms(
    cells_df: pd.DataFrame,
    radius_px: float,
    x_col: str = "centroid_x_px",
    y_col: str = "centroid_y_px",
) -> pd.DataFrame:
    """Greedy NMS by centroid proximity. Higher ``type_prob`` wins.
    Keeps the first occurrence in each radius_px cluster.
    """
    if len(cells_df) == 0:
        return cells_df
    df = cells_df.sort_values("type_prob", ascending=False).reset_index(drop=True)
    coords = df[[x_col, y_col]].to_numpy()
    keep = np.ones(len(df), dtype=bool)
    tree = cKDTree(coords)
    for i in range(len(df)):
        if not keep[i]:
            continue
        idxs = tree.query_ball_point(coords[i], r=radius_px)
        for j in idxs:
            if j != i and keep[j]:
                keep[j] = False
    return df[keep].reset_index(drop=True)


@torch.no_grad()
def run_one_image(
    img_path: str,
    model,
    device: str,
    args,
) -> pd.DataFrame:
    """Full pipeline for one image. Returns deduped per-cell DataFrame in
    the *source* (input image) pixel space."""
    img = read_rgb_image(img_path)
    src_h, src_w = img.shape[:2]
    scale = args.source_mpp / args.target_mpp  # >1 means upsample
    img_r = resample(img, scale)
    img_p, (pad_h, pad_w) = pad_to_multiple(img_r, args.patch_size)
    ph, pw = img_p.shape[:2]

    tiles = tile_indices(ph, pw, args.patch_size, args.overlap_px)
    if not tiles:
        _warn("run_one_image",
              expected=">=1 tile",
              got=f"shape=({ph},{pw}) patch={args.patch_size}",
              fallback="skip image")
        return pd.DataFrame()

    cells_global: list[dict] = []
    # Forward patches in mini-batches
    for batch_start in range(0, len(tiles), args.batch_size):
        batch_tiles = tiles[batch_start: batch_start + args.batch_size]
        batch_imgs = torch.stack([
            img_to_normalized_tensor(img_p[y: y + args.patch_size,
                                           x: x + args.patch_size])
            for (y, x) in batch_tiles
        ]).to(device)
        out = model(batch_imgs)
        out["nuclei_binary_map"] = F.softmax(out["nuclei_binary_map"], dim=1)
        out["nuclei_type_map"] = F.softmax(out["nuclei_type_map"], dim=1)
        _, type_preds = model.calculate_instance_map(
            out, magnification=args.magnification
        )
        # type_preds is a list[dict_of_instances], one per batch elem.
        for (y0, x0), instances in zip(batch_tiles, type_preds):
            for _idx, inst in instances.items():
                # CellViT stores centroid as [x, y] (column, row).
                cx, cy = inst["centroid"]
                t_int = int(inst["type"])
                if t_int == 0:
                    continue  # skip background
                cells_global.append({
                    "centroid_x_resampled": float(cx + x0),
                    "centroid_y_resampled": float(cy + y0),
                    "cell_type": t_int,
                    "type_prob": float(inst["type_prob"]),
                })

    if not cells_global:
        return pd.DataFrame()

    df = pd.DataFrame(cells_global)

    # Drop cells inside the padded region
    valid = (df["centroid_x_resampled"] < img_r.shape[1]) & \
            (df["centroid_y_resampled"] < img_r.shape[0])
    if (~valid).any():
        df = df[valid].reset_index(drop=True)

    # NMS in resampled-image space (1 px @ target_mpp = target_mpp micrometres).
    nms_radius_resampled_px = args.nms_radius_um / args.target_mpp
    df = centroid_nms(
        df,
        radius_px=nms_radius_resampled_px,
        x_col="centroid_x_resampled",
        y_col="centroid_y_resampled",
    )

    # Rescale centroids back to source-image pixel space.
    df["centroid_x_px"] = df["centroid_x_resampled"] / scale
    df["centroid_y_px"] = df["centroid_y_resampled"] / scale

    # Clamp into source bounds (numerical safety after rescale)
    df = df[(df["centroid_x_px"] < src_w) & (df["centroid_y_px"] < src_h)]

    return df[["centroid_x_px", "centroid_y_px", "cell_type", "type_prob"]].reset_index(drop=True)


def main() -> None:
    args = parse_arguments()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    _bootstrap_cellvit_imports(args.cellvit_repo)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        _warn("main.device", expected="CUDA available",
              got="torch.cuda.is_available()=False", fallback="falling back to CPU")
        device = "cpu"

    paths = discover_images(args.input_path, args.image_glob)
    if not paths:
        raise RuntimeError(
            f"No images found under {args.input_path} with pattern {args.image_glob}"
        )
    if args.max_images is not None:
        paths = paths[: args.max_images]
    print(f"[INFO] {len(paths)} images to process on {device}", flush=True)

    os.makedirs(args.output_path, exist_ok=True)

    model = load_cellvit(
        args.weights, args.num_nuclei_classes, args.num_tissue_classes, device
    )

    t0 = time.time()
    n_total_cells = 0
    for i, p in enumerate(paths):
        stem = Path(p).stem
        out_csv = os.path.join(args.output_path, f"{stem}_pseudolabels.csv")
        if os.path.exists(out_csv):
            _warn("main",
                  expected=f"new output for {stem}",
                  got=f"existing {out_csv}",
                  fallback="overwriting")
        df = run_one_image(p, model, device, args)
        df.to_csv(out_csv, index=False)
        n_total_cells += len(df)
        if (i + 1) % 25 == 0 or (i + 1) == len(paths):
            elapsed = time.time() - t0
            print(
                f"  ... {i + 1}/{len(paths)} images "
                f"({n_total_cells} cells, {elapsed:.0f}s)",
                flush=True,
            )

    print(
        f"[DONE] wrote {len(paths)} _pseudolabels.csv files to {args.output_path} "
        f"({n_total_cells} cells total, {time.time() - t0:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
