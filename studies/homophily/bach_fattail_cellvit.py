# Run CellViT on BACH and compute the per-node H_node fat-tail under CellViT
# pseudo-labels, i.e. CellViT cells as graph nodes. BACH is unlabelled, so this
# extends the fat-tail diagnostic from the labelled cohorts to a label-free one.
#
# Method: run 05_cellvit_inference.py per image, build an undirected Delaunay graph
# over the predicted centroids, compute per-node H_node with CellViT types as labels,
# aggregate across images at the 0.3 and 0.5 thresholds, and split the counts by BACH
# graph-level class (Normal / Benign / InSitu / Invasive).
#
# What justifies the pipeline is the NuCLS fold-1 gate (CellViT++/SAM-H with the
# nucls_super head): ARI 0.560, Cohen kappa 0.709 over 263 FOVs and 5308 matched cells.
#
# Cell types are PanNuke's 1..5; background (0) is dropped at inference time.

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay


def _warn(context: str, expected, got, fallback) -> None:
    print(
        f"[WARN] {context}: expected={expected}, got={got}, fallback={fallback}",
        flush=True,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pseudolabels_dir",
        type=str,
        required=True,
        help="Directory of CellViT _pseudolabels.csv files (one per BACH image), "
        "as produced by 05_cellvit_inference.py .",
    )
    parser.add_argument(
        "--bach_classes_csv",
        type=str,
        default=None,
        help="Optional path to BACH microscopy_ground_truth.csv (image_id,class). "
        "If provided, also emits a per-class breakdown of the fat-tail.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON path for the fat-tail summary.",
    )
    parser.add_argument(
        "--output_plot",
        type=str,
        default=None,
        help="Optional histogram PNG.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.3, 0.5],
        help="Tail-count thresholds, matching the labelled-cohort analysis.",
    )
    parser.add_argument(
        "--min_cells",
        type=int,
        default=10,
        help="Skip images with fewer than this many CellViT cells (WARN logged).",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Smoke-test cap.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def delaunay_edges_undirected(xy: np.ndarray) -> np.ndarray:
    """Return [2, 2E] edge_index with both directions of each undirected
    Delaunay edge, deduped. Same convention as the PanNuke comparison."""
    if len(xy) < 3:
        return np.zeros((2, 0), dtype=np.int64)
    tri = Delaunay(xy)
    es = set()
    for s in tri.simplices:
        a, b, c = sorted(int(x) for x in s)
        es.add((a, b)); es.add((a, c)); es.add((b, c))
    if not es:
        return np.zeros((2, 0), dtype=np.int64)
    arr = np.array(sorted(es), dtype=np.int64).T
    return np.concatenate([arr, arr[[1, 0]]], axis=1)


def per_node_h_node(edge_index: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Zhu et al. 2020 per-node H_node.

    Per node v, the fraction of v's neighbours with the same label as v.
    Isolated nodes -> NaN. Self-loops excluded.
    """
    n = len(y)
    if n == 0:
        return np.array([], dtype=np.float64)
    src, dst = edge_index[0], edge_index[1]
    mask = src != dst
    src, dst = src[mask], dst[mask]
    if len(src) == 0:
        return np.full(n, np.nan, dtype=np.float64)
    same = (y[src] == y[dst]).astype(np.float64)
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    np.add.at(num, src, same)
    np.add.at(den, src, 1.0)
    out = np.full(n, np.nan, dtype=np.float64)
    nonzero = den > 0
    out[nonzero] = num[nonzero] / den[nonzero]
    return out


def tail_stats(values: np.ndarray, thresholds: list) -> dict:
    v = values[np.isfinite(values)]
    n = len(v)
    if n == 0:
        return {"n_total": int(len(values)), "n_finite": 0,
                "mean": float("nan"), "median": float("nan"),
                "percentiles": {}, "tail_below": {}}
    return {
        "n_total": int(len(values)),
        "n_finite": int(n),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "percentiles": {
            "p1": float(np.quantile(v, 0.01)),
            "p5": float(np.quantile(v, 0.05)),
            "p10": float(np.quantile(v, 0.10)),
            "p25": float(np.quantile(v, 0.25)),
            "p50": float(np.quantile(v, 0.50)),
            "p75": float(np.quantile(v, 0.75)),
            "p90": float(np.quantile(v, 0.90)),
            "p95": float(np.quantile(v, 0.95)),
        },
        "tail_below": {
            f"<{t}": {"count": int((v < t).sum()),
                      "fraction": float((v < t).mean())}
            for t in thresholds
        },
    }


def _bach_class_from_stem(stem: str) -> str:
    """BACH per-image class inferred from filename prefix:
    n*=Normal, b*=Benign, is*=InSitu, iv*=Invasive."""
    s = stem.lower()
    if s.startswith("iv"):
        return "Invasive"
    if s.startswith("is"):
        return "InSitu"
    if s.startswith("b"):
        return "Benign"
    if s.startswith("n"):
        return "Normal"
    return "Unknown"


def main() -> None:
    args = parse_arguments()
    np.random.seed(args.seed)

    csv_paths = sorted(
        str(p) for p in Path(args.pseudolabels_dir).glob("*_pseudolabels.csv")
    )
    if not csv_paths:
        raise RuntimeError(
            f"No *_pseudolabels.csv found under {args.pseudolabels_dir}"
        )
    if args.max_images is not None:
        csv_paths = csv_paths[: args.max_images]
    print(f"[INFO] {len(csv_paths)} BACH images to process", flush=True)

    # Optional: BACH graph-level class map
    image_class: dict[str, str] = {}
    if args.bach_classes_csv is not None and os.path.exists(args.bach_classes_csv):
        bach_csv = pd.read_csv(args.bach_classes_csv, header=None,
                               names=["sample_id", "class"])
        for _, row in bach_csv.iterrows():
            image_class[str(row["sample_id"]).replace(".tif", "")] = str(row["class"])
        print(f"[INFO] loaded {len(image_class)} BACH class labels", flush=True)

    all_h: list[np.ndarray] = []
    per_image: list[dict] = []
    by_class: dict[str, list[np.ndarray]] = {}

    n_skipped = 0
    n_total_cells = 0
    for p in csv_paths:
        stem = Path(p).stem.replace("_pseudolabels", "")
        df = pd.read_csv(p)
        if len(df) < args.min_cells:
            _warn(
                "main",
                expected=f"at least {args.min_cells} cells per image",
                got=f"{len(df)} cells in {stem}",
                fallback="skipping image",
            )
            n_skipped += 1
            continue
        xy = df[["centroid_y_px", "centroid_x_px"]].to_numpy()
        types = df["cell_type"].to_numpy(dtype=np.int64)
        n_total_cells += len(types)

        # Delaunay over CellViT centroids
        ei = delaunay_edges_undirected(xy)
        if ei.shape[1] == 0:
            n_skipped += 1
            continue
        h = per_node_h_node(ei, types)
        all_h.append(h)

        # Per-image stats
        h_finite = h[np.isfinite(h)]
        per_image_rec = {
            "sample_id": stem,
            "class": _bach_class_from_stem(stem)
            if not image_class else image_class.get(stem, _bach_class_from_stem(stem)),
            "n_cells": int(len(types)),
            "n_edges": int(ei.shape[1] // 2),
            "h_node_mean": float(h_finite.mean()) if h_finite.size else float("nan"),
            "h_node_median": float(np.median(h_finite)) if h_finite.size else float("nan"),
            "frac_h_node_lt_0_3": float((h_finite < 0.3).mean())
            if h_finite.size else float("nan"),
            "frac_h_node_lt_0_5": float((h_finite < 0.5).mean())
            if h_finite.size else float("nan"),
            "class_distribution": {
                str(int(k)): int(v) for k, v in
                pd.Series(types).value_counts().sort_index().items()
            },
        }
        per_image.append(per_image_rec)
        by_class.setdefault(per_image_rec["class"], []).append(h)

    if not all_h:
        raise RuntimeError(
            f"All {len(csv_paths)} BACH images were skipped; no fat-tail to report."
        )

    h_all = np.concatenate(all_h)
    stats_all = tail_stats(h_all, args.thresholds)

    per_class_stats: dict[str, dict] = {}
    for cls, lst in by_class.items():
        h_cls = np.concatenate(lst)
        per_class_stats[cls] = tail_stats(h_cls, args.thresholds)

    summary = {
        "pseudolabels_dir": args.pseudolabels_dir,
        "n_images_input": len(csv_paths),
        "n_images_used": len(per_image),
        "n_images_skipped": n_skipped,
        "n_cells_total": int(len(h_all)),
        "n_cells_finite": int(np.isfinite(h_all).sum()),
        "thresholds": args.thresholds,
        "h_node_all": stats_all,
        "h_node_by_class": per_class_stats,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "per_image": per_image}, f, indent=2)

    print("\n===== BACH H_node fat-tail (CellViT pseudo-labels) =====")
    print(f"  images_used:    {len(per_image)} / {len(csv_paths)} ({n_skipped} skipped)")
    print(f"  total cells:    {len(h_all)}")
    print(f"  mean H_node:    {stats_all['mean']:.4f}")
    print(f"  median H_node:  {stats_all['median']:.4f}")
    for t in args.thresholds:
        tb = stats_all["tail_below"][f"<{t}"]
        print(f"  tail H_node < {t}: {tb['fraction'] * 100:.2f} %  "
              f"({tb['count']} / {stats_all['n_finite']})")
    print("\n  Per BACH graph-level class:")
    for cls in sorted(per_class_stats.keys()):
        s = per_class_stats[cls]
        bands = "  ".join(
            f"<{t}={s['tail_below'][f'<{t}']['fraction'] * 100:.2f}%"
            for t in args.thresholds
        )
        print(f"    {cls:<10}  n_cells={s['n_finite']:>6}  "
              f"mean={s['mean']:.3f}  {bands}")

    print(f"\nWrote {args.output}")

    if args.output_plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h_finite = h_all[np.isfinite(h_all)]
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        bins = np.linspace(0, 1, 41)
        ax.hist(h_finite, bins=bins, alpha=0.75, color="tab:purple",
                density=True, label="BACH (CellViT pseudo)")
        for t in args.thresholds:
            ax.axvline(t, color="k", linestyle="--", linewidth=0.7)
        ax.set_xlabel("H_node")
        ax.set_ylabel("density")
        ax.set_title("BACH: per-node H_node under CellViT pseudo-labels")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_plot, dpi=160)
        plt.close(fig)
        print(f"Wrote {args.output_plot}")


if __name__ == "__main__":
    main()
