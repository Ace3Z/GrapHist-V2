# High-level image feature extraction for cell and edge regions.

import numpy as np
import cupy as cp
from skimage.measure import regionprops_table

from gpu_helpers import (
    gpu_skew,
    gpu_kurtosis,
    gpu_rgb2gray,
    gpu_graycomatrix,
    gpu_graycoprops,
    centroid_distance_signature,
)


# ---------------------------------------------------------------------------
# Allowed morphological property sets
# ---------------------------------------------------------------------------

_VALID_MORPH_PROPERTIES = {
    frozenset(("orientation", "axis_major_length", "axis_minor_length",
               "eccentricity", "area", "perimeter", "solidity", "extent")),
    frozenset(("axis_major_length", "axis_minor_length", "area", "perimeter")),
}


# ---------------------------------------------------------------------------
# High-level feature extraction
# ---------------------------------------------------------------------------

def compute_region_features(
    curr_img,
    curr_seg_mask,
    img_mpp,
    morph_properties,
    polygon_vertices=None,
):
    """
    Compute image-derived features for a region on GPU.

    The number of output features depends on the parameters:
    - Cells (default): 96 features (18 color + 25 Fourier + 36 GLCM +
      6 grayscale + 10 morphological + 1 probability handled separately).
    - Edges (polygon_vertices=None, reduced morph_properties): 66 features
      (18 color + 36 GLCM + 6 grayscale + 6 morphological, the last group being
      area, perimeter, both axis lengths, and the derived circularity and
      elongation).

    Args:
        curr_img:          CuPy array [H, W, 3] uint8 — the cropped RGB image.
        curr_seg_mask:     CuPy array [H, W] int32 — binary mask (1 = region of
                           interest, 0 = background).
        img_mpp:           float — microns per pixel.
        morph_properties:  tuple of regionprops property names to compute.
                           Must be one of the predefined sets in
                           ``_VALID_MORPH_PROPERTIES``.
        polygon_vertices:  CuPy array [V, 2] float — polygon vertices (row, col)
                           describing the region boundary.  If None, Fourier
                           shape descriptors are skipped (used for edges).

    Returns:
        gpu_feature_vector:  numpy 1-D array with the GPU-computed features
                             (color intensity 18 + [fourier 25] + GLCM 36 +
                             grayscale 6).
        fourier_sizes:       list[int] — number of Fourier coefficients per
                             resolution (empty list when skipped).
        props:               dict from skimage.regionprops_table, augmented with
                             circularity and elongation when applicable.
    """

    # Validate morph_properties
    if frozenset(morph_properties) not in _VALID_MORPH_PROPERTIES:
        raise ValueError(
            f"morph_properties must be one of the predefined sets, "
            f"got {morph_properties}"
        )

    # Accumulate all GPU features
    gpu_arrays = []

    # --- Color intensity (18 features) ---
    where_seg_mask = cp.where(curr_seg_mask == 1)
    masked_pixels = curr_img[where_seg_mask].astype(cp.float64)

    gpu_arrays.append(cp.min(masked_pixels, axis=0))
    gpu_arrays.append(cp.max(masked_pixels, axis=0))
    gpu_arrays.append(cp.mean(masked_pixels, axis=0))
    gpu_arrays.append(cp.std(masked_pixels, axis=0))
    gpu_arrays.append(gpu_skew(masked_pixels, axis=0))
    gpu_arrays.append(gpu_kurtosis(masked_pixels, axis=0))

    # --- Fourier shape descriptors (25 features, optional) ---
    fourier_sizes = []
    if polygon_vertices is not None:
        centered_polygon = polygon_vertices - cp.mean(
            polygon_vertices, axis=0, keepdims=True
        )
        polygon_signature = centroid_distance_signature(centered_polygon, img_mpp)

        for n_feat in [20, 30]:
            ff = cp.abs(cp.fft.rfft(polygon_signature, n=n_feat))
            dc = ff[0]
            if float(dc.get()) == 0:
                processed = cp.zeros_like(ff[1:])
            else:
                processed = ff[1:] / dc
            gpu_arrays.append(processed)
            fourier_sizes.append(int(processed.shape[0]))

    # --- GLCM texture features (36 features) ---
    gray_img = gpu_rgb2gray(curr_img.astype(cp.float64) / 255.0)
    gray_img = (gray_img * 255).astype(cp.uint8)

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = gpu_graycomatrix(gray_img, [1], angles, 256, symmetric=True, normed=True)

    glcm_properties = [
        "ASM", "contrast", "correlation",
        "dissimilarity", "energy", "homogeneity"
    ]
    all_glcm_props = gpu_graycoprops(glcm, glcm_properties)

    for prop in glcm_properties:
        pv = all_glcm_props[prop][0]
        gpu_arrays.append(cp.concatenate([
            cp.mean(pv).reshape(1), cp.std(pv).reshape(1),
            gpu_skew(pv).reshape(1), gpu_kurtosis(pv).reshape(1),
            cp.min(pv).reshape(1), cp.max(pv).reshape(1)
        ]))

    # --- Grayscale intensity (6 features) ---
    gray_masked = gray_img[where_seg_mask].astype(cp.float64)
    gpu_arrays.append(cp.concatenate([
        cp.mean(gray_masked).reshape(1),  cp.std(gray_masked).reshape(1),
        gpu_skew(gray_masked).reshape(1), gpu_kurtosis(gray_masked).reshape(1),
        cp.min(gray_masked).reshape(1),   cp.max(gray_masked).reshape(1),
    ]))

    # Bulk GPU -> CPU transfer
    gpu_feature_vector = cp.concatenate(gpu_arrays).get()

    # --- Morphological features via regionprops (CPU) ---
    curr_seg_mask_cpu = cp.asnumpy(curr_seg_mask)
    props = regionprops_table(
        curr_seg_mask_cpu,
        properties=morph_properties,
    )

    if "area" in props and "perimeter" in props:
        circularities = [
            (4 * np.pi * area / (perimeter**2)) if perimeter != 0 else 0
            for area, perimeter in zip(props["area"], props["perimeter"])
        ]
        props["circularity"] = np.array(circularities)

    if "axis_major_length" in props and "axis_minor_length" in props:
        elongations = [
            (major / minor) if minor != 0 else 0
            for major, minor in zip(props["axis_major_length"], props["axis_minor_length"])
        ]
        props["elongation"] = np.array(elongations)

    return gpu_feature_vector, fourier_sizes, props


def pack_features_to_dict(
    gpu_feature_vector,
    fourier_sizes,
    props,
    img_mpp,
    probability=None,
):
    """
    Pack the raw feature arrays into a named measurements dict.

    This produces the canonical feature column ordering used by both
    cell and edge feature CSVs.

    Args:
        gpu_feature_vector:  numpy 1-D array from compute_region_features.
        fourier_sizes:       list[int] from compute_region_features (empty
                             list when Fourier features were skipped).
        props:               dict from compute_region_features.
        img_mpp:             float — microns per pixel.
        probability:         float or None — detection probability.  If None,
                             the probability column is omitted (edge mode).

    Returns:
        dict mapping feature name -> float value.
    """

    glcm_properties = [
        "ASM", "contrast", "correlation",
        "dissimilarity", "energy", "homogeneity"
    ]
    stat_names = ("mean", "std", "skew", "kurtosis", "min", "max")

    measurements_dict = {}

    # Probability (1 feature, optional)
    if probability is not None:
        measurements_dict["probability"] = float(probability)

    # Unpack the GPU feature vector
    idx = 0

    # Color intensity (18 features)
    for stat in ("min_intensity", "max_intensity", "mean_intensity",
                 "std_intensity", "skew_intensity", "kurtosis_intensity"):
        for ch in ("R", "G", "B"):
            measurements_dict[f"{stat}_{ch}"] = float(gpu_feature_vector[idx]); idx += 1

    # Morphology
    for key in props:
        val = float(props[key][0])
        if key in ("axis_major_length", "axis_minor_length", "perimeter"):
            val *= img_mpp
        elif key == "area":
            val *= img_mpp**2
        measurements_dict[key] = val

    # Fourier descriptors (25 features when present)
    for n_feat, n_coeffs in zip([20, 30], fourier_sizes):
        for i in range(n_coeffs):
            measurements_dict[f"FD_{n_feat}_{i}"] = float(gpu_feature_vector[idx]); idx += 1

    # GLCM texture stats (36 features)
    for prop in glcm_properties:
        for stat in stat_names:
            measurements_dict[f"{stat}_{prop}"] = float(gpu_feature_vector[idx]); idx += 1

    # Grayscale intensity stats (6 features)
    for stat in stat_names:
        measurements_dict[f"{stat}_intensity_gray_scale"] = float(gpu_feature_vector[idx]); idx += 1

    return measurements_dict
