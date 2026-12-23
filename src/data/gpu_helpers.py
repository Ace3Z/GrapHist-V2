# Low-level GPU helper functions for image feature computation.

import numpy as np
import cupy as cp


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def resolve_num_gpus(num_gpus: int = 0) -> int:
    """Return the number of GPUs to use.

    Args:
        num_gpus: User-requested count.  0 means "auto-detect all available".
                  Any positive value caps to the number actually present.

    Returns:
        Resolved GPU count (>= 1).
    """
    available = cp.cuda.runtime.getDeviceCount()
    if num_gpus <= 0:
        return max(available, 1)
    return min(num_gpus, available)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def gpu_skew(data, axis=0):
    """Compute skewness on GPU using CuPy."""
    mean = cp.mean(data, axis=axis, keepdims=True)
    diff = data - mean
    m2 = cp.mean(diff**2, axis=axis)
    m3 = cp.mean(diff**3, axis=axis)
    valid = m2 > 1e-14
    safe_m2 = cp.where(valid, m2, cp.ones_like(m2))
    return cp.where(valid, m3 / cp.power(safe_m2, 1.5), cp.zeros_like(m3))


def gpu_kurtosis(data, axis=0):
    """Compute excess kurtosis on GPU using CuPy."""
    mean = cp.mean(data, axis=axis, keepdims=True)
    diff = data - mean
    m2 = cp.mean(diff**2, axis=axis)
    m4 = cp.mean(diff**4, axis=axis)
    valid = m2 > 1e-14
    safe_m2 = cp.where(valid, m2, cp.ones_like(m2))
    return cp.where(valid, (m4 / cp.power(safe_m2, 2)) - 3.0, cp.zeros_like(m4))


# ---------------------------------------------------------------------------
# Color conversion
# ---------------------------------------------------------------------------

def gpu_rgb2gray(image):
    """Convert RGB to grayscale on GPU (ITU-R BT.709 coefficients, matching skimage)."""
    return (
        0.2125 * image[:, :, 0]
        + 0.7154 * image[:, :, 1]
        + 0.0721 * image[:, :, 2]
    )


# ---------------------------------------------------------------------------
# GLCM
# ---------------------------------------------------------------------------

def gpu_graycomatrix(image, distances, angles, levels, symmetric=True, normed=True):
    """
    Compute Gray-Level Co-occurrence Matrix (GLCM) on GPU using CuPy.
    Equivalent to skimage.feature.graycomatrix.
    """
    h, w = image.shape
    glcm = cp.zeros((levels, levels, len(distances), len(angles)), dtype=cp.float64)

    for d_idx, d in enumerate(distances):
        for a_idx, angle in enumerate(angles):
            # Offsets follow skimage convention: row_off = sin(a)*d, col_off = cos(a)*d
            row_off = int(round(np.sin(angle) * d))
            col_off = int(round(np.cos(angle) * d))

            # Valid source pixel ranges
            r_start = max(0, -row_off)
            r_end = min(h, h - row_off)
            c_start = max(0, -col_off)
            c_end = min(w, w - col_off)

            if r_start >= r_end or c_start >= c_end:
                continue

            i_pixels = (
                image[r_start:r_end, c_start:c_end].ravel().astype(cp.int64)
            )
            j_pixels = (
                image[
                    r_start + row_off : r_end + row_off,
                    c_start + col_off : c_end + col_off
                ]
                .ravel()
                .astype(cp.int64)
            )

            # Compute co-occurrence counts via flat indexing and bincount
            flat_idx = i_pixels * levels + j_pixels
            counts = cp.bincount(flat_idx, minlength=levels * levels)
            glcm[:, :, d_idx, a_idx] = counts.reshape(levels, levels).astype(cp.float64)

            if symmetric:
                glcm[:, :, d_idx, a_idx] += glcm[:, :, d_idx, a_idx].T.copy()

            if normed:
                total = glcm[:, :, d_idx, a_idx].sum()
                if total > 0:
                    glcm[:, :, d_idx, a_idx] /= total

    return glcm


def gpu_graycoprops(glcm, properties):
    """
    Compute multiple GLCM properties in a single pass on GPU.
    Returns dict mapping property name -> (num_dist, num_angles) CuPy array.
    Equivalent to skimage.feature.graycoprops called per property.
    """
    num_dist = glcm.shape[2]
    num_angles = glcm.shape[3]
    num_levels = glcm.shape[0]

    I, J = cp.meshgrid(
        cp.arange(num_levels, dtype=cp.float64),
        cp.arange(num_levels, dtype=cp.float64),
        indexing="ij"
    )

    results = {
        prop: cp.zeros((num_dist, num_angles), dtype=cp.float64)
        for prop in properties
    }

    for d in range(num_dist):
        for a in range(num_angles):
            P = glcm[:, :, d, a]
            diff = I - J
            diff_sq = diff**2
            P_sq = P**2

            for prop in properties:
                if prop == "ASM":
                    results[prop][d, a] = cp.sum(P_sq)
                elif prop == "contrast":
                    results[prop][d, a] = cp.sum(P * diff_sq)
                elif prop == "correlation":
                    mu_i = cp.sum(I * P)
                    mu_j = cp.sum(J * P)
                    sigma_i = cp.sqrt(cp.sum(P * (I - mu_i) ** 2))
                    sigma_j = cp.sqrt(cp.sum(P * (J - mu_j) ** 2))
                    near_zero = (sigma_i < 1e-15) | (sigma_j < 1e-15)
                    cov = cp.sum(P * (I - mu_i) * (J - mu_j))
                    safe_denom = cp.where(near_zero, cp.ones_like(sigma_i), sigma_i * sigma_j)
                    results[prop][d, a] = cp.where(near_zero, 1.0, cov / safe_denom)
                elif prop == "dissimilarity":
                    results[prop][d, a] = cp.sum(P * cp.abs(diff))
                elif prop == "energy":
                    results[prop][d, a] = cp.sqrt(cp.sum(P_sq))
                elif prop == "homogeneity":
                    results[prop][d, a] = cp.sum(P / (1.0 + diff_sq))

    return results


# ---------------------------------------------------------------------------
# Shape descriptors
# ---------------------------------------------------------------------------

def centroid_distance_signature(X: cp.ndarray, img_pixel_resolution: float):
    """Computes distance of polygon edges from centroid on GPU."""
    X = X * img_pixel_resolution
    means_ = cp.mean(X, axis=0)
    return cp.sqrt((X[:, 0] - means_[0]) ** 2 + (X[:, 1] - means_[1]) ** 2)
