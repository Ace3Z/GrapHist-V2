#!/usr/bin/env python
# Persist the pooled (disjoint-union, micro-averaged) edge homophily reported for the
# cell graphs (the 0.76-0.83 range).
#
# This value is NOT in tail_metrics.json, which stores only the per-graph macro-mean.
# It is recomputed from the raw .pt graphs through this repository's own functions
# (homophily_metrics.edge_homophily + _strip_virtual_node, main_fat_tail.discover_graphs)
# so that it matches the codebase exactly.
import json, os, sys
import torch
from torch_geometric.transforms import ToUndirected

BUNDLE = os.environ.get("HOMOPHILY_BUNDLE")
if not BUNDLE:
    BUNDLE = os.path.expanduser("~/uni/mp_final_results/homophily")
    print(f"[WARN] HOMOPHILY_BUNDLE not set, falling back to {BUNDLE}", file=sys.stderr)
# This repository first, so the value is recomputed with the code shipped here;
# the bundle copy is a fallback for anyone running against an old bundle.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BUNDLE, "code"))
from homophily_metrics import edge_homophily, _strip_virtual_node   # noqa: E402
from main_fat_tail import discover_graphs                            # noqa: E402

IN = os.path.join(BUNDLE, "input_data")
DATASETS = [
    ("nucls_super", f"{IN}/NuCLS"),   ("nucls_main", f"{IN}/NuCLS"),
    ("pannuke_20x", f"{IN}/panuke"),  ("pannuke_40x", f"{IN}/panuke"),
    ("bach", f"{IN}/MP_raw/BACH"),    ("bracs", f"{IN}/MP_raw/BRACS"),
    ("breakhis", f"{IN}/MP_raw/BreakHis"),
]

to_und = ToUndirected()
out = {}
for ds, root in DATASETS:
    edge_blocks, label_blocks, offset = [], [], 0
    for p in discover_graphs(root, ds):
        d = torch.load(p, weights_only=False)
        d = to_und(d)
        y = getattr(d, "labels", None)
        if y is None:
            y = getattr(d, "label", None)
        if y is None or not torch.is_tensor(y) or y.dim() != 1:
            continue
        ei, y_local, _ = _strip_virtual_node(d.edge_index, y.long())
        if int(y_local.size(0)) < 2 or ei.numel() == 0:
            continue
        edge_blocks.append(ei + offset)
        label_blocks.append(y_local)
        offset += int(y_local.size(0))
    mega_ei = torch.cat(edge_blocks, dim=1)
    mega_y = torch.cat(label_blocks, dim=0)
    he = edge_homophily(mega_ei, mega_y)   # micro-averaged over the disjoint union
    out[ds] = {
        "pooled_edge_homophily": round(float(he), 4),
        "n_graphs": len(edge_blocks),
        "n_nodes": int(mega_y.size(0)),
        "n_directed_edges_undirected": int(mega_ei.size(1)),
    }
    print(f"{ds:13s} pooled_edge_homophily={he:.4f}  (graphs={len(edge_blocks)}, nodes={int(mega_y.size(0))})", flush=True)

meta = {
    "_description": "Pooled (disjoint-union, micro-averaged) edge homophily per dataset, "
                    "recomputed from input_data/*.pt with the bundle's edge_homophily. "
                    "Backs the paper's Appendix 'pooled edge homophily 0.76-0.83' (labelled datasets). "
                    "Differs from tail_metrics.json's per-graph macro-mean (0.75-0.82).",
    "_reproduce": "python paper_metrics/compute_pooled_edge_homophily.py  (project conda environment, GPU node)",
    "_code_commit": "97e65d9 (homophily-heterophily-metrics)",
    "per_dataset": out,
}
dst = os.path.join(BUNDLE, "paper_metrics", "pooled_edge_homophily.json")
os.makedirs(os.path.dirname(dst), exist_ok=True)
json.dump(meta, open(dst, "w"), indent=2)
print("wrote", dst, flush=True)
