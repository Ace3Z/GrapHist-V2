from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch_geometric.transforms import ToUndirected

from homophily_metrics import (
    _strip_virtual_node,
    _warn,
    adjusted_homophily,
    class_homophily,
    edge_homophily,
    node_homophily,
)
_DATASET_DEFAULT_NUM_CLASSES = {
    "nucls_super": 4,
    "nucls_main": 7,
    "pannuke_20x": 5,
    "pannuke_40x": 5,
    # Breast-cancer cohorts, CellViT++/nucls_super pseudo-labels (4 classes).
    "bach": 4,
    "breakhis": 4,
    "bracs": 4,
}


_DATASET_PATTERNS = {
    "nucls_super": ["processed/rgb_new_graph_dataset_super/*.pt"],
    "nucls_main":  ["processed/rgb_new_graph_dataset_main/*.pt"],
    "pannuke_20x": ["processed/fold_*/images_new_graph_dataset_20x/*.pt"],
    "pannuke_40x": ["processed/fold_*/images_new_graph_dataset_40x/*.pt"],
    # Breast-cancer cohorts, CellViT++/nucls_super pseudo-labels.
    # data_root expected to be the cohort dir (e.g. .../MP_raw/BACH/).
    "bach":     ["tiles_new_graph_dataset_224_cellvit_nucls_super/*.pt"],
    "breakhis": ["tiles_new_graph_dataset_224_cellvit_nucls_super/*.pt"],
    "bracs":    ["tiles_new_graph_dataset_224_cellvit_nucls_super/*.pt"],
}


def discover_graphs(data_root: str, dataset: str) -> list:
    """Find ``.pt`` graphs under ``data_root``.

    Tries the dataset-specific glob pattern(s) first; falls back to a
    handful of general patterns so the CLI also works when the user
    points ``--data_root`` directly at a leaf directory.
    """
    seen: set = set()
    out: list = []

    for pat_rel in _DATASET_PATTERNS.get(dataset, []):
        full = os.path.join(data_root, pat_rel)
        for p in glob.glob(full):
            if p not in seen:
                seen.add(p)
                out.append(p)

    if out:
        print(
            f"[INFO] discover_graphs[{dataset}]: matched {len(out)} .pt files "
            f"under {_DATASET_PATTERNS.get(dataset, [])}",
            flush=True,
        )
    else:
        fallback_patterns = [
            os.path.join(data_root, "*.pt"),
            os.path.join(data_root, "processed", "*.pt"),
            os.path.join(data_root, "rgb_new_graph_dataset_*", "processed", "*.pt"),
            os.path.join(data_root, "rgb_new_graph_dataset_*", "*.pt"),
            os.path.join(data_root, "processed", "rgb_new_graph_dataset_*", "*.pt"),
        ]
        for pat in fallback_patterns:
            for p in glob.glob(pat):
                if p not in seen:
                    seen.add(p)
                    out.append(p)

    out.sort()
    return out


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        choices=sorted(_DATASET_DEFAULT_NUM_CLASSES.keys()),
        required=True,
    )
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.3, 0.5],
        help="Heterophily cutoffs for tail counts (one or more).",
    )
    parser.add_argument("--max_graphs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def tail_stats(values: np.ndarray, thresholds) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    finite_arr = arr[finite]
    n = int(arr.size)
    n_finite = int(finite_arr.size)
    if n_finite == 0:
        return {
            "n": n, "n_finite": 0,
            "mean": float("nan"), "median": float("nan"), "std": float("nan"),
            "iqr": float("nan"), "skew": float("nan"), "kurtosis_excess": float("nan"),
            "min": float("nan"), "max": float("nan"),
            "tail_below": {f"<{t}": {"count": 0, "fraction": 0.0} for t in thresholds},
            "percentiles": {f"p{p}": float("nan") for p in (1, 5, 10, 25, 50, 75)},
        }

    from scipy.stats import skew, kurtosis

    p25, p75 = np.percentile(finite_arr, [25, 75])
    return {
        "n": n,
        "n_finite": n_finite,
        "mean": float(finite_arr.mean()),
        "median": float(np.median(finite_arr)),
        "std": float(finite_arr.std(ddof=1)) if n_finite > 1 else 0.0,
        "iqr": float(p75 - p25),
        "skew": float(skew(finite_arr)),
        "kurtosis_excess": float(kurtosis(finite_arr, fisher=True)),
        "min": float(finite_arr.min()),
        "max": float(finite_arr.max()),
        "tail_below": {
            f"<{t}": {
                "count": int(np.sum(finite_arr < t)),
                "fraction": float(np.mean(finite_arr < t)),
            }
            for t in thresholds
        },
        "percentiles": {
            f"p{p}": float(np.percentile(finite_arr, p))
            for p in (1, 5, 10, 25, 50, 75)
        },
    }


def collect_graph_metrics(graph_paths, num_classes):
    """Iterate per .pt graph and collect:
       - per-graph H_edge / H_node / H_class / H_adj scalars,
       - per-node H_node values with their (sample_id, within-sample idx).

    Single-class graphs contribute h_edge=1.0 and per_node H_node = 1.0 for every
    non-isolated node; H_class and H_adj are NaN for those.
    """
    to_und = ToUndirected()

    per_graph_h_edge = []
    per_graph_h_node = []
    per_graph_h_class = []
    per_graph_h_adj = []

    pn_h_node = []
    pn_sample = []
    pn_node_idx = []

    skipped = 0
    n_isolated_total = 0

    for p in graph_paths:
        try:
            d = torch.load(p, weights_only=False)
        except Exception as exc:
            _warn("collect_graph_metrics.load",
                  expected=f"loadable .pt at {p}", got=repr(exc), fallback="skipped")
            skipped += 1
            continue

        labels = getattr(d, "labels", None)
        if labels is None:
            labels = getattr(d, "label", None)
        if labels is None or not torch.is_tensor(labels) or labels.dim() != 1:
            skipped += 1
            continue

        d = to_und(d)
        ei, y, stripped = _strip_virtual_node(d.edge_index, labels.long())
        n = int(y.size(0))
        if n < 2 or ei.size(1) == 0:
            skipped += 1
            continue

        sid = getattr(d, "sample_id", None) or os.path.splitext(os.path.basename(p))[0]

        h_e = edge_homophily(ei, y)
        h_n_mean, h_n_per_node = node_homophily(ei, y)

        unique = torch.unique(y)
        if int(unique.numel()) < 2:
            h_c = float("nan")
            h_adj_clipped = float("nan")
        else:
            h_c = class_homophily(ei, y, num_classes)
            h_adj_clipped, _ = adjusted_homophily(ei, y, num_classes)

        per_graph_h_edge.append(float(h_e))
        per_graph_h_node.append(float(h_n_mean))
        per_graph_h_class.append(float(h_c))
        per_graph_h_adj.append(float(h_adj_clipped))

        h_n_np = h_n_per_node.numpy().astype(np.float64)
        n_iso = int(np.isnan(h_n_np).sum())
        n_isolated_total += n_iso

        pn_h_node.append(h_n_np)
        pn_sample.extend([str(sid)] * n)
        pn_node_idx.extend(list(range(n)))

    if skipped:
        _warn("collect_graph_metrics",
              expected=f"all {len(graph_paths)} graphs usable",
              got=f"skipped {skipped}", fallback="kept the rest")

    if not per_graph_h_edge:
        raise RuntimeError("collect_graph_metrics: no usable graphs")

    return {
        "per_graph_h_edge": np.asarray(per_graph_h_edge),
        "per_graph_h_node": np.asarray(per_graph_h_node),
        "per_graph_h_class": np.asarray(per_graph_h_class),
        "per_graph_h_adj": np.asarray(per_graph_h_adj),
        "per_node_h_node": np.concatenate(pn_h_node),
        "per_node_sample_id": np.asarray(pn_sample, dtype=object),
        "per_node_idx_in_sample": np.asarray(pn_node_idx, dtype=np.int64),
        "n_graphs_used": len(per_graph_h_edge),
        "n_skipped": skipped,
        "n_isolated_total": n_isolated_total,
    }


def write_tail_summary_csv(stats_per_metric: dict, thresholds, path: str) -> None:
    rows = []
    for metric, stats in stats_per_metric.items():
        for t in thresholds:
            tb = stats["tail_below"][f"<{t}"]
            rows.append({
                "metric": metric,
                "threshold": t,
                "count": tb["count"],
                "total_finite": stats["n_finite"],
                "fraction": tb["fraction"],
            })
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "threshold", "count", "total_finite", "fraction"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_per_graph_hist(per_graph_arrays: dict, thresholds, path: str, title: str) -> None:
    metrics = ("per_graph_h_edge", "per_graph_h_node", "per_graph_h_class", "per_graph_h_adj")
    pretty = {"per_graph_h_edge": "H_edge", "per_graph_h_node": "H_node",
              "per_graph_h_class": "H_class", "per_graph_h_adj": "H_adj"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()
    for ax, m in zip(axes, metrics):
        arr = per_graph_arrays[m]
        finite = arr[np.isfinite(arr)]
        ax.hist(finite, bins=40, range=(0.0, 1.0), color="steelblue", edgecolor="white")
        for t in thresholds:
            n_below = int(np.sum(finite < t))
            frac = n_below / max(finite.size, 1)
            ax.axvline(t, color="crimson", linestyle="--", linewidth=1)
            ax.text(t, ax.get_ylim()[1] * 0.92,
                    f" <{t}: {n_below} ({100 * frac:.1f}%)",
                    color="crimson", fontsize=8, va="top")
        ax.set_title(f"{pretty[m]}  (n={finite.size})")
        ax.set_xlim(-0.05, 1.05)
        ax.set_xlabel(pretty[m])
        ax.set_ylabel("graphs")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_node_hist(per_node_h_node: np.ndarray, thresholds, path: str, title: str) -> None:
    finite = per_node_h_node[np.isfinite(per_node_h_node)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(finite, bins=50, range=(0.0, 1.0), color="darkgreen", edgecolor="white")
    for t in thresholds:
        n_below = int(np.sum(finite < t))
        frac = n_below / max(finite.size, 1)
        ax.axvline(t, color="crimson", linestyle="--", linewidth=1)
        ax.text(t, ax.get_ylim()[1] * 0.95,
                f" <{t}: {n_below:,} ({100 * frac:.2f}%)",
                color="crimson", fontsize=9, va="top")
    ax.set_title(f"{title}  (n_nodes={finite.size:,}, isolated excluded)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("per-node H_node")
    ax.set_ylabel("nodes")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_arguments()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_classes = (
        args.num_classes if args.num_classes is not None
        else _DATASET_DEFAULT_NUM_CLASSES[args.dataset]
    )

    out_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    paths = discover_graphs(args.data_root, args.dataset)
    if args.max_graphs is not None:
        paths = paths[: args.max_graphs]
    if not paths:
        raise RuntimeError(
            f"No .pt graphs for {args.dataset!r} under {args.data_root}"
        )
    print(f"Discovered {len(paths)} graphs for {args.dataset}", flush=True)

    bundle = collect_graph_metrics(paths, num_classes)
    print(
        f"Used {bundle['n_graphs_used']} graphs ({bundle['n_skipped']} skipped). "
        f"Isolated nodes total: {bundle['n_isolated_total']}",
        flush=True,
    )

    stats = {
        "per_graph_h_edge":  tail_stats(bundle["per_graph_h_edge"],  args.thresholds),
        "per_graph_h_node":  tail_stats(bundle["per_graph_h_node"],  args.thresholds),
        "per_graph_h_class": tail_stats(bundle["per_graph_h_class"], args.thresholds),
        "per_graph_h_adj":   tail_stats(bundle["per_graph_h_adj"],   args.thresholds),
        "per_node_h_node":   tail_stats(bundle["per_node_h_node"],   args.thresholds),
    }

    out = {
        "dataset": args.dataset,
        "num_classes": num_classes,
        "thresholds": list(args.thresholds),
        "n_graphs_used": bundle["n_graphs_used"],
        "n_skipped_graphs": bundle["n_skipped"],
        "n_nodes_total": int(bundle["per_node_h_node"].size),
        "n_isolated_total": bundle["n_isolated_total"],
        "stats": stats,
    }

    json_path = os.path.join(out_dir, "tail_metrics.json")
    npz_path = os.path.join(out_dir, "per_node_h_node.npz")
    csv_path = os.path.join(out_dir, "tail_summary.csv")
    hist_g = os.path.join(out_dir, "hist_per_graph.png")
    hist_n = os.path.join(out_dir, "hist_per_node.png")

    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)
    np.savez(
        npz_path,
        h_node=bundle["per_node_h_node"].astype(np.float32),
        sample_id=bundle["per_node_sample_id"],
        node_idx_in_sample=bundle["per_node_idx_in_sample"],
    )
    write_tail_summary_csv(stats, args.thresholds, csv_path)
    plot_per_graph_hist(
        {k: bundle[k] for k in (
            "per_graph_h_edge", "per_graph_h_node", "per_graph_h_class", "per_graph_h_adj"
        )},
        args.thresholds,
        hist_g,
        title=f"Per-graph homophily distributions: {args.dataset}",
    )
    plot_per_node_hist(
        bundle["per_node_h_node"],
        args.thresholds,
        hist_n,
        title=f"Per-node H_node distribution: {args.dataset}",
    )

    print()
    print("===== Tail counts =====")
    for metric, s in stats.items():
        line = f"{metric:<22} n={s['n_finite']:>7}  median={s['median']:.3f}  skew={s['skew']:+.2f}  kurt_excess={s['kurtosis_excess']:+.2f}"
        for t in args.thresholds:
            tb = s["tail_below"][f"<{t}"]
            line += f"  <{t}: {tb['count']:,} ({100 * tb['fraction']:.2f}%)"
        print(line)

    print(f"\nWrote {json_path}")
    print(f"Wrote {npz_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {hist_g}")
    print(f"Wrote {hist_n}")


if __name__ == "__main__":
    main()
