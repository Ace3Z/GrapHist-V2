from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def _warn(context: str, expected, got, fallback) -> None:
    print(
        f"[WARN] {context}: expected={expected}, got={got}, fallback={fallback}",
        flush=True,
    )


def _strip_virtual_node(edge_index: Tensor, y: Tensor):
    """Detect and remove a single virtual node (as added by ``AddVirtualNode``).

    A virtual node is heuristically identified as any node whose source-degree
    in the undirected ``edge_index`` is ``>= 0.95 * (N - 1)`` — i.e. it is
    connected to nearly every other node. Returns ``(edge_index, y, removed_ids)``.

    Raw ``.pt`` files saved by ``src/data/04_save_dataset.py`` should never
    trigger this, so a non-empty ``removed_ids`` list always emits a WARN.
    """
    n = int(y.size(0))
    if n < 2 or edge_index.numel() == 0:
        return edge_index, y, []

    deg = torch.zeros(n, dtype=torch.float, device=y.device)
    deg.scatter_add_(
        0, edge_index[0], torch.ones(edge_index.size(1), dtype=torch.float, device=y.device)
    )
    suspect = (deg >= 0.95 * (n - 1)).nonzero(as_tuple=False).flatten()
    if suspect.numel() == 0:
        return edge_index, y, []

    keep = torch.ones(n, dtype=torch.bool, device=y.device)
    keep[suspect] = False
    new_id = torch.full((n,), -1, dtype=torch.long, device=y.device)
    new_id[keep] = torch.arange(int(keep.sum().item()), device=y.device)
    mask = keep[edge_index[0]] & keep[edge_index[1]]
    return new_id[edge_index[:, mask]], y[keep], suspect.tolist()


def edge_homophily(edge_index: Tensor, y: Tensor) -> float:
    """H_edge per Pei et al. 2020.

    Counts directed edges with matching source/target labels divided by total
    directed edges. Invariant under ``ToUndirected`` (numerator and denominator
    both double).

    Self-loops are stripped first to match the reference implementation in
    ``SitaoLuan/ACM-GNN`` (``synthetic-experiments/homophily.py``,
    ``adj = adj - diag(diag(adj))``); a self-loop would always count as a
    same-class edge and inflate H_edge.
    """
    if edge_index.numel() == 0:
        raise ValueError("edge_homophily: edge_index is empty")
    src, dst = edge_index[0], edge_index[1]
    keep = src != dst
    if int((~keep).sum().item()) > 0:
        src, dst = src[keep], dst[keep]
        if src.numel() == 0:
            raise ValueError("edge_homophily: only self-loops in edge_index")
    return float((y[src] == y[dst]).float().mean().item())


def node_homophily(edge_index: Tensor, y: Tensor):
    """H_node per Zhu et al. 2020.

    Returns ``(mean_excluding_isolated, per_node_value)`` where isolated nodes
    receive ``NaN`` and are excluded from the mean (with WARN).
    """
    n = int(y.size(0))
    src, dst = edge_index[0], edge_index[1]
    same = (y[src] == y[dst]).float()

    num = torch.zeros(n, dtype=torch.float, device=y.device)
    num.scatter_add_(0, src, same)
    deg = torch.zeros(n, dtype=torch.float, device=y.device)
    deg.scatter_add_(0, src, torch.ones_like(same))

    isolated = deg == 0
    n_iso = int(isolated.sum().item())
    if n_iso > 0:
        _warn(
            "node_homophily",
            expected=f"all {n} nodes have neighbors",
            got=f"{n_iso}/{n} isolated",
            fallback="excluded from mean",
        )

    per_node = torch.where(
        deg > 0, num / deg.clamp(min=1.0), torch.full_like(num, float("nan"))
    )
    valid = ~isolated
    if int(valid.sum().item()) == 0:
        return float("nan"), per_node
    return float(per_node[valid].mean().item()), per_node


def class_homophily(
    edge_index: Tensor, y: Tensor, num_classes: Optional[int] = None
) -> float:
    """H_class per ACM paper Eq. (3) (= Lim et al. 2021 "edge insensitive").

    ``H_class(G) = (1 / (C − 1)) Σ_k max(0, h_k − |C_k| / N)``

    where ``h_k`` is the per-class edge homophily restricted to source class k:

    ``h_k = (#edges (u, v) with y_u = y_v = k) / Σ_{v: y_v = k} d_v``

    ``|C_k|`` is the number of nodes in class k, ``N`` is total nodes.
    Range ``[0, 1]``. Tries to avoid sensitivity to imbalanced classes
    (paper §2.2).
    """
    if num_classes is None:
        num_classes = int(y.max().item()) + 1
    if num_classes < 2:
        _warn(
            "class_homophily",
            expected=">= 2 classes",
            got=str(num_classes),
            fallback="NaN",
        )
        return float("nan")

    src, dst = edge_index[0], edge_index[1]
    n = int(y.size(0))

    # Degree per node, then sum of degrees per class.
    deg = torch.zeros(n, dtype=torch.float, device=y.device)
    deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float))
    deg_per_class = torch.zeros(num_classes, dtype=torch.float, device=y.device)
    deg_per_class.scatter_add_(0, y, deg)

    # Same-class edge count per source class.
    same_mask = (y[src] == y[dst])
    same_per_class = torch.zeros(num_classes, dtype=torch.float, device=y.device)
    same_per_class.scatter_add_(0, y[src], same_mask.float())

    # h_k with safe division.
    h_k = torch.where(
        deg_per_class > 0,
        same_per_class / deg_per_class.clamp(min=1.0),
        torch.zeros_like(deg_per_class),
    )

    base = torch.bincount(y, minlength=num_classes).float() / float(n)
    contrib = (h_k - base).clamp(min=0.0)
    return float(contrib.sum().item() / (num_classes - 1))


def adjusted_homophily(
    edge_index: Tensor, y: Tensor, num_classes: Optional[int] = None
):
    """Adjusted homophily per Platonov et al. 2023.

    ``H_adj = (h_edge − Σ_k (D_k / 2|E|)²) / (1 − Σ_k (D_k / 2|E|)²)``

    where ``D_k = Σ_{v: y_v = k} d_v`` and ``2|E|`` is total degree (each
    undirected edge contributes 2). Range ``[-1, 1]``: 0 means the graph
    is no more class-correlated than expected by chance under the degree-
    weighted class distribution.

    Not in the ACM paper itself, but reported alongside ``H_class`` because
    it is the current standard for class-imbalance-corrected homophily and
    its sign discriminates heterophilic (< 0) from homophilic (> 0).

    Returns ``(h_adj_clipped_to_[0, 1], h_adj_signed_in_[-1, 1])``.
    """
    if num_classes is None:
        num_classes = int(y.max().item()) + 1
    if num_classes < 2:
        _warn(
            "adjusted_homophily",
            expected=">= 2 classes",
            got=str(num_classes),
            fallback="NaN",
        )
        return float("nan"), float("nan")

    src = edge_index[0]
    deg = torch.zeros(int(y.size(0)), dtype=torch.float, device=y.device)
    deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float))
    total_deg = float(deg.sum().item())
    if total_deg == 0:
        _warn(
            "adjusted_homophily",
            expected="non-empty edges",
            got="total degree 0",
            fallback="NaN",
        )
        return float("nan"), float("nan")

    p_bar = torch.zeros(num_classes, dtype=torch.float, device=y.device)
    p_bar.scatter_add_(0, y, deg)
    p_bar = p_bar / total_deg
    sum_p2 = float((p_bar ** 2).sum().item())
    if sum_p2 >= 1.0 - 1e-12:
        _warn(
            "adjusted_homophily",
            expected="sum p_bar^2 < 1",
            got=str(sum_p2),
            fallback="NaN (degenerate single-class)",
        )
        return float("nan"), float("nan")

    h_edge = edge_homophily(edge_index, y)
    h_signed = (h_edge - sum_p2) / (1.0 - sum_p2)
    return max(0.0, h_signed), h_signed
