import os
import random
import torch
import pathlib
import tifffile
import openslide
import numpy as np
from PIL import Image, ImageDraw
from csbdeep.data import Normalizer, normalize_mi_ma


class CustomNormalizer(Normalizer):
    def __init__(self, mi, ma):
        self.mi, self.ma = mi, ma

    def before(self, x, axes):
        return normalize_mi_ma(x, self.mi, self.ma, dtype=np.float32)

    def after(*args, **kwargs):
        assert False

    @property
    def do_after(self):
        return False


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def read_image(
    img_path: str,
    single_patch=False,
    return_res=False,
    loc=(0, 0),
    level=0,
    size=(4000, 4000),
):
    """
    Read the image in either tif, png, jpg, or svs format.
    """

    suffix = pathlib.Path(img_path).suffix

    if not os.path.exists(img_path):
        print(f"This image was not found: {img_path}")
        return

    if suffix in [".tif", ".tiff"]:
        img = tifffile.imread(img_path)
        return img

    elif suffix in [".png", ".jpg", ".jpeg"]:
        img_PIL = Image.open(img_path)
        img = np.array(img_PIL.convert("RGB"))
        return img

    elif suffix in [".svs"]:
        wsi = openslide.OpenSlide(img_path)
        if single_patch:
            img = np.array(wsi.read_region(loc, level, size).convert("RGB"))
        else:
            img = np.array(
                wsi.read_region((0, 0), 0, wsi.level_dimensions[0]).convert("RGB")
            )

        if return_res:
            mpp_x = float(wsi.properties["openslide.mpp-x"])
            mpp_y = float(wsi.properties["openslide.mpp-y"])
            dims = wsi.dimensions
            assert mpp_x == mpp_y, "MPP x and y are different"
            return img, mpp_x, dims

        else:
            return img

    else:
        raise NotImplementedError


def coords_to_roi(coords: np.ndarray, p_dims: tuple) -> np.ndarray:
    """
    Converts the list of coordinations to an array of segmentations where
    zero is background and the other values represent the cells.
    """
    mask = Image.fromarray(np.zeros(p_dims, dtype=np.int16))
    draw = ImageDraw.Draw(mask)

    nuc_idx = 1
    for nuc in range(coords.shape[0]):
        nuc_coords = coords[nuc]  # size 2, 32
        nuc_coords = nuc_coords.T
        nuc_coords = [(row[1], row[0]) for row in nuc_coords]
        draw.polygon(nuc_coords, fill=(nuc_idx))
        nuc_idx += 1

    return np.array(mask)


# ---------------------------------------------------------------------------
# Geometry: oriented bounding box between two cells
# ---------------------------------------------------------------------------


def _line_polygon_intersections(origin, direction, polygon):
    """
    Find intersection points of an infinite line with a closed polygon.

    The line is parameterised as  ``P(t) = origin + t * direction``.

    Args:
        origin:    numpy array (2,) — a point on the line (row, col).
        direction: numpy array (2,) — direction vector of the line.
        polygon:   numpy array (V, 2) — ordered vertices of the polygon
                   (row, col).  The polygon is implicitly closed (last vertex
                   connects back to the first).

    Returns:
        numpy array (K, 2) of intersection points and their *t* parameters
        as a second array (K,).  K >= 0.
    """
    V = polygon.shape[0]
    pts = []
    ts = []
    for i in range(V):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % V]
        edge = p2 - p1

        denom = direction[0] * edge[1] - direction[1] * edge[0]
        if abs(denom) < 1e-12:
            continue  # parallel

        dp = p1 - origin
        t = (dp[0] * edge[1] - dp[1] * edge[0]) / denom
        s = (dp[0] * direction[1] - dp[1] * direction[0]) / denom

        if 0.0 <= s <= 1.0:
            pt = origin + t * direction
            pts.append(pt)
            ts.append(t)

    if len(pts) == 0:
        return np.empty((0, 2)), np.empty((0,))
    return np.array(pts), np.array(ts)


def compute_edge_box(
    center_a,
    center_b,
    polygon_a,
    polygon_b,
    min_side=3,
    mode="partial",
):
    """
    Compute the oriented bounding box of the inter-cellular region between
    two connected cells.

    The algorithm follows the specification:

    1.  **Height direction** — the unit vector from *center_a* to *center_b*.
    2.  **Width direction** — the perpendicular of the height vector.
    3.  For each cell the orthogonal line through its centre intersects the
        cell polygon at two "extreme" points.  The per-cell width is
        ``2 * max(|extreme − centre|)``.  The effective width is the
        maximum of the two cells' widths.
    4.  The height endpoints depend on ``mode``:

        - ``"exclusive"`` — the box starts where the centroid line *exits*
          cell A and ends where it *enters* cell B, so no cell pixels are
          included.
        - ``"partial"`` — the box extends from centroid A to centroid B.
        - ``"full"`` — the box covers the full cell extent along the
          centroid line: from the *entry* point of cell A (farthest from B)
          to the *exit* point of cell B (farthest from A).

    5.  The final box has the computed width and height, oriented along the
        centroid-connecting direction.

    Args:
        center_a:   numpy (2,) — centroid of cell A (row, col) in pixel coords.
        center_b:   numpy (2,) — centroid of cell B (row, col).
        polygon_a:  numpy (V, 2) — boundary vertices of cell A (row, col).
        polygon_b:  numpy (V, 2) — boundary vertices of cell B (row, col).
        min_side:   int — minimum box side length in pixels.
        mode:       str — one of ``"exclusive"``, ``"partial"``, ``"full"``.

    Returns:
        box_center:  numpy (2,) — centre of the oriented box (row, col).
        width:       float — width of the box (perpendicular to A→B).
        height:      float — height of the box (along A→B direction).
        d_hat:       numpy (2,) — unit vector along A→B (the height axis).
        n_hat:       numpy (2,) — unit vector perpendicular (the width axis).
        corners:     numpy (4, 2) — the four corners of the oriented box
                     (row, col), ordered counter-clockwise.

    Raises:
        ValueError if no valid box can be constructed (e.g. overlapping cells)
        or if *mode* is not recognised.
    """
    valid_modes = ("exclusive", "partial", "full")
    if mode not in valid_modes:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {valid_modes}."
        )

    center_a = np.asarray(center_a, dtype=np.float64)
    center_b = np.asarray(center_b, dtype=np.float64)

    d = center_b - center_a
    length = np.linalg.norm(d)
    if length < 1e-12:
        raise ValueError("Cell centres coincide; cannot construct edge box.")

    d_hat = d / length                         # height direction
    n_hat = np.array([-d_hat[1], d_hat[0]])    # width direction (90° CCW)

    # --- width ----------------------------------------------------------
    # For each cell, intersect the orthogonal line through its centre with
    # the cell polygon and measure the half-widths.
    def _cell_half_width(center, polygon):
        pts, _ = _line_polygon_intersections(center, n_hat, polygon)
        if pts.shape[0] < 2:
            # Fallback: project all polygon vertices onto n_hat
            projs = polygon @ n_hat
            c_proj = center @ n_hat
            return np.max(np.abs(projs - c_proj))
        dists = np.abs((pts - center) @ n_hat)
        return np.max(dists)

    hw_a = _cell_half_width(center_a, polygon_a)
    hw_b = _cell_half_width(center_b, polygon_b)
    half_width = max(hw_a, hw_b)
    width = max(2.0 * half_width, float(min_side))

    # --- height ---------------------------------------------------------
    # Intersect the A→B line with each cell polygon.  All *t* values are
    # relative to center_a along d_hat.
    pts_a, ts_a = _line_polygon_intersections(center_a, d_hat, polygon_a)
    pts_b, ts_b = _line_polygon_intersections(center_a, d_hat, polygon_b)

    if mode == "exclusive":
        # Box starts where the line *exits* cell A (max t) and ends where
        # it *enters* cell B (min t) — no cell pixels included.
        if ts_a.size >= 1:
            start_t = np.max(ts_a)
        else:
            projs = (polygon_a - center_a) @ d_hat
            start_t = np.max(projs)

        if ts_b.size >= 1:
            end_t = np.min(ts_b)
        else:
            projs = (polygon_b - center_a) @ d_hat
            end_t = np.min(projs)

    elif mode == "partial":
        # Box extends from centroid A to centroid B.
        start_t = 0.0
        end_t = length

    else:  # mode == "full"
        # Box covers the full cell extent: from the *entry* point of cell A
        # (farthest from B, i.e. min t) to the *exit* point of cell B
        # (farthest from A, i.e. max t).
        if ts_a.size >= 1:
            start_t = np.min(ts_a)
        else:
            projs = (polygon_a - center_a) @ d_hat
            start_t = np.min(projs)

        if ts_b.size >= 1:
            end_t = np.max(ts_b)
        else:
            projs = (polygon_b - center_a) @ d_hat
            end_t = np.max(projs)

    start_point = center_a + start_t * d_hat
    end_point = center_a + end_t * d_hat

    height = end_t - start_t
    if height < min_side:
        # Cells are very close / overlapping — enforce a minimum gap.
        mid_t = (start_t + end_t) / 2.0
        start_t = mid_t - min_side / 2.0
        end_t = mid_t + min_side / 2.0
        height = float(min_side)
        start_point = center_a + start_t * d_hat
        end_point = center_a + end_t * d_hat

    box_center = (start_point + end_point) / 2.0

    # --- corners --------------------------------------------------------
    hw_vec = (width / 2.0) * n_hat
    hh_vec = (height / 2.0) * d_hat
    corners = np.array([
        box_center - hh_vec - hw_vec,
        box_center - hh_vec + hw_vec,
        box_center + hh_vec + hw_vec,
        box_center + hh_vec - hw_vec,
    ])

    return box_center, width, height, d_hat, n_hat, corners
