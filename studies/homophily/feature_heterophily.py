from __future__ import annotations

import os
import sys

import torch
from torch import Tensor


# homophily_metrics sits next to this file; make that work no matter where the
# interpreter was started from.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from homophily_metrics import _warn, _strip_virtual_node  # noqa: E402

from torch_geometric.utils import get_laplacian  # noqa: E402


def _zscore(X: Tensor) -> Tensor:
    """Per-channel z-score with WARN on zero-variance channels.

    Zero-variance channels are *explicitly zeroed* (rather than divided
    by a clamped tiny epsilon) so a near-constant channel cannot blow
    up into a noise-dominated direction.
    """
    mean = X.mean(dim=0, keepdim=True)
    std = X.std(dim=0, keepdim=True).squeeze(0)
    safe = std > 0
    n_zero = int((~safe).sum().item())
    if n_zero > 0:
        _warn(
            "_zscore",
            expected=f"all {X.size(1)} channels non-degenerate",
            got=f"{n_zero} zero-variance channels",
            fallback="zeroed (channel removed from cosine signal)",
        )
    out = X - mean
    out[:, safe] = out[:, safe] / std[safe]
    out[:, ~safe] = 0.0
    return out


def feature_affinity(
    edge_index: Tensor,
    X: Tensor,
    normalize: bool = True,
    exclude_self_loops: bool = True,
) -> float:
    """Local node affinity per Qiao & Pang (TAM, NeurIPS 2023,
    arXiv:2306.00006): mean cosine similarity of node features over
    edges. Returns scalar in ``[-1, 1]``; higher = more
    feature-homophilic.

    ``normalize=True`` z-scores each feature column before cosine.
    The TAM reference impl does this; without it, hand-crafted
    feature scales dominate the cosine and the metric becomes
    feature-magnitude similarity rather than feature-shape similarity.

    ``exclude_self_loops=True`` skips ``(v, v)`` pairs which would
    always give cosine = 1 and inflate the metric.

    Raises ``ValueError`` on empty edge_index (no edges to average).
    """
    if edge_index.numel() == 0:
        raise ValueError("feature_affinity: edge_index is empty")
    src, dst = edge_index[0], edge_index[1]
    if exclude_self_loops:
        keep = src != dst
        src, dst = src[keep], dst[keep]
        if src.numel() == 0:
            raise ValueError(
                "feature_affinity: only self-loops in edge_index after stripping"
            )

    X = X.float()
    if normalize:
        X = _zscore(X)

    cos = torch.nn.functional.cosine_similarity(X[src], X[dst], dim=1)
    return float(cos.mean().item())


def dirichlet_energy(
    edge_index: Tensor,
    X: Tensor,
    normalize: bool = True,
) -> float:
    """Normalised Dirichlet energy ``tr(X^T L_sym X) / ||X||_F²``
    where ``L_sym = I - D^{-1/2} A D^{-1/2}``. Lower = features are
    smoother across edges = feature-homophilic. Returns scalar in
    ``[0, ∞)`` when ``normalize=True`` (bounded by 2 for symmetric
    normalised Laplacian).

    ``normalize=True`` divides by the Frobenius norm squared so the
    score is comparable across graphs of different feature scale.

    Implementation uses ``torch_geometric.utils.get_laplacian`` with
    symmetric normalisation, then ``tr(X^T L X) = sum_e w_e
    X[src[e]] · X[dst[e]]`` over the sparse Laplacian's edges
    (including diagonal entries).
    """
    if X.size(0) == 0:
        raise ValueError("dirichlet_energy: X has 0 nodes")
    if edge_index.numel() == 0:
        raise ValueError("dirichlet_energy: edge_index is empty")

    X = X.float()
    n = X.size(0)
    edge_index_L, edge_weight_L = get_laplacian(
        edge_index, normalization="sym", num_nodes=n
    )
    src, dst = edge_index_L[0], edge_index_L[1]
    # tr(X^T L X) = sum_e w_e (X[src] · X[dst])
    dot = (X[src] * X[dst]).sum(dim=-1)
    energy = float((edge_weight_L * dot).sum().item())

    if normalize:
        x_norm_sq = float((X * X).sum().item())
        if x_norm_sq > 0:
            energy = energy / x_norm_sq
    return energy


def per_graph_feature_metrics(data) -> dict:
    """Compute feature-heterophily diagnostics for a single PyG ``Data``
    object. Applies the same defensive virtual-node strip as the
    fat-tail pipeline so the metrics are comparable across runs.

    Returns ``None`` if the graph has < 2 nodes or no edges after the
    virtual-node strip (same convention as the fat-tail pipeline in
    ``main_fat_tail.py``).
    """
    from torch_geometric.transforms import ToUndirected

    d = ToUndirected()(data)
    # Strip virtual node if present (use a dummy y since _strip_virtual_node
    # only needs y for the keep mask shape; we discard the returned y).
    n_initial = int(d.x.size(0))
    dummy_y = torch.zeros(n_initial, dtype=torch.long)
    ei, _, stripped = _strip_virtual_node(d.edge_index, dummy_y)
    if stripped:
        _warn(
            "per_graph_feature_metrics",
            expected="no virtual node",
            got=f"{len(stripped)} suspected virtual nodes id={stripped}",
            fallback="stripped from graph",
        )
        # Slice X accordingly: keep all nodes EXCEPT the stripped ones.
        keep = torch.ones(n_initial, dtype=torch.bool)
        keep[torch.tensor(stripped, dtype=torch.long)] = False
        X = d.x[keep]
    else:
        X = d.x

    if X.size(0) < 2 or ei.size(1) == 0:
        return None

    affinity_norm = feature_affinity(ei, X, normalize=True, exclude_self_loops=True)
    affinity_raw = feature_affinity(ei, X, normalize=False, exclude_self_loops=True)
    energy_norm = dirichlet_energy(ei, X, normalize=True)
    energy_raw = dirichlet_energy(ei, X, normalize=False)

    return {
        "feature_affinity": affinity_norm,
        "feature_affinity_raw": affinity_raw,
        "dirichlet_energy": energy_norm,
        "dirichlet_energy_raw": energy_raw,
        "n_nodes": int(X.size(0)),
        "n_edges": int(ei.size(1)),
    }
