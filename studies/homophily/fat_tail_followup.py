# Stat-reviewer follow-up analyses on the 3 cohort fat-tail outputs.

from __future__ import annotations
import json, os, sys, time, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch

LABEL_MAP = {0: "tumor_any", 1: "nonTIL_stromal", 2: "sTIL", 3: "other_nucleus"}


def _env_path(var: str, default: Path) -> Path:
    """Read a path from the environment, warning when the default is used."""
    val = os.environ.get(var)
    if not val:
        print(f"[WARN] {var} not set, falling back to {default}", flush=True)
        return default
    return Path(val)


# Cohort graphs in, follow-up JSONs out. Override with MP_RAW / FAT_TAIL_OUT.
RAW = _env_path("MP_RAW", Path.home() / "uni/MP_raw")
OUT_ROOT = _env_path("FAT_TAIL_OUT", Path.home() / "scratch/fat_tail_results")
COHORT_DIR = {"bach": "BACH", "breakhis": "BreakHis", "bracs": "BRACS"}
SLIDE_RE = re.compile(r"^(.+)_x\d+_y\d+\.pt$")
BOOTSTRAP_N = 2000
SEED = 42


def warn(ctx, expected, got, fallback):
    print(f"[WARN] {ctx}: expected={expected}, got={got}, fallback={fallback}", flush=True)


def per_node_h(edge_index: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-node H_node over UNDIRECTED edges (Zhu 2020). Stored edges are
    directed in our wrapper output; add reverse edges before counting."""
    n = y.shape[0]
    # Append reverse edges so per-source counting covers all incident edges.
    ei = np.concatenate([edge_index, edge_index[[1, 0]]], axis=1)
    src, dst = ei[0], ei[1]
    same = (y[src] == y[dst]).astype(np.float64)
    num = np.zeros(n, dtype=np.float64)
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(num, src, same)
    np.add.at(deg, src, 1.0)
    out = np.full(n, np.nan, dtype=np.float64)
    nz = deg > 0
    out[nz] = num[nz] / deg[nz]
    return out


def collect_per_tile(cohort: str):
    """Yield per-tile metrics."""
    out_dir = RAW / COHORT_DIR[cohort] / "tiles_new_graph_dataset_224_cellvit_nucls_super"
    files = sorted(out_dir.glob("*.pt"))
    print(f"[INFO] {cohort}: {len(files)} tiles", flush=True)
    for p in files:
        m = SLIDE_RE.match(p.name)
        if not m:
            warn("collect", f"filename {p.name}", "no slide match", "skip tile"); continue
        slide_id = m.group(1)
        d = torch.load(p, weights_only=False)
        # Tolerate both Data and dict
        ei = (d.edge_index if hasattr(d, "edge_index") else d["edge_index"]).cpu().numpy()
        y = (d.labels if hasattr(d, "labels") else d["labels"]).cpu().numpy().astype(np.int64)
        ea = (d.edge_attr if hasattr(d, "edge_attr") else d.get("edge_attr"))
        ea = ea.cpu().numpy().squeeze() if ea is not None else None
        n_stardist_total = int(d.n_stardist_total if hasattr(d, "n_stardist_total") else d.get("n_stardist_total", y.shape[0]))
        n_matched = int(d.n_matched if hasattr(d, "n_matched") else d.get("n_matched", y.shape[0]))
        yield slide_id, p.name, ei, y, ea, n_stardist_total, n_matched


def analyse(cohort: str):
    t0 = time.time()
    rng = np.random.default_rng(SEED)  # re-seed per cohort for reproducibility
    # Aggregate per-slide tiles + per-tile statistics.
    per_tile = []  # rows: (slide_id, name, n_finite, n_below_03, n_below_05, n_dropped)
    all_class_counts = np.zeros(4, dtype=np.int64)
    dist_band_short_num = 0.0; dist_band_short_den = 0
    dist_band_long_num  = 0.0; dist_band_long_den  = 0
    dist_band_short_below03 = 0; dist_band_long_below03 = 0
    dist_band_short_nfinite = 0; dist_band_long_nfinite = 0
    for slide_id, name, ei, y, ea, n_total, n_matched in collect_per_tile(cohort):
        h = per_node_h(ei, y)
        finite = np.isfinite(h)
        nf = int(finite.sum())
        b03 = int((h[finite] < 0.3).sum())
        b05 = int((h[finite] < 0.5).sum())
        n_dropped = int(n_total - n_matched)
        per_tile.append({
            "slide_id": slide_id, "name": name,
            "n_kept": int(y.shape[0]),
            "n_finite": nf,
            "n_below_03": b03,
            "n_below_05": b05,
            "n_stardist_total": n_total,
            "n_dropped": n_dropped,
        })
        for c in range(4):
            all_class_counts[c] += int((y == c).sum())
        # Distance-stratified
        if ea is not None and ea.ndim == 1 and ea.shape[0] == ei.shape[1]:
            # Distance-stratified: split edges short (<=20 µm) vs long (20-60 µm)
            short_mask = ea <= 20.0
            long_mask = (ea > 20.0) & (ea <= 60.0)
            # Per-node restricted-band H
            for mask in (short_mask, long_mask):
                if mask.sum() == 0:
                    continue
                ei_sub = ei[:, mask]
                h_sub = per_node_h(ei_sub, y)
                fin = np.isfinite(h_sub)
                nfin = int(fin.sum())
                below = int((h_sub[fin] < 0.3).sum())
                mean_h = float(np.nanmean(h_sub)) if nfin > 0 else 0.0
                if mask is short_mask:
                    dist_band_short_num += mean_h * nfin
                    dist_band_short_den += nfin
                    dist_band_short_below03 += below
                    dist_band_short_nfinite += nfin
                else:
                    dist_band_long_num += mean_h * nfin
                    dist_band_long_den += nfin
                    dist_band_long_below03 += below
                    dist_band_long_nfinite += nfin
    print(f"[INFO] {cohort}: per-tile collection took {time.time()-t0:.1f}s", flush=True)

    # Pooled per-cell stats
    total_finite = sum(t["n_finite"] for t in per_tile)
    total_below_03 = sum(t["n_below_03"] for t in per_tile)
    total_below_05 = sum(t["n_below_05"] for t in per_tile)
    pooled_frac_03 = total_below_03 / total_finite if total_finite else float("nan")
    pooled_frac_05 = total_below_05 / total_finite if total_finite else float("nan")

    # Class baseline
    n_class_total = int(all_class_counts.sum())
    class_props = (all_class_counts / max(n_class_total, 1)).tolist()
    baseline_h = float(sum(p**2 for p in class_props))

    # Slide-clustered bootstrap on per-tile-mean H<0.3
    # First: per-tile descriptive H<0.3 fraction (Hv distribution)
    slide_to_tiles = defaultdict(list)
    for t in per_tile:
        if t["n_finite"] > 0:
            slide_to_tiles[t["slide_id"]].append(t)
    slides = list(slide_to_tiles.keys())
    n_slides = len(slides)
    print(f"[INFO] {cohort}: {n_slides} unique slides", flush=True)

    def cohort_stat_from_slides(slide_subset):
        """Pooled per-cell H<0.3 across the union of tiles from slide_subset."""
        nf = 0; b03 = 0
        for s in slide_subset:
            for t in slide_to_tiles[s]:
                nf += t["n_finite"]
                b03 += t["n_below_03"]
        return b03 / nf if nf else float("nan")

    pointest = cohort_stat_from_slides(slides)
    boot = np.zeros(BOOTSTRAP_N, dtype=np.float64)
    for i in range(BOOTSTRAP_N):
        sample = rng.choice(slides, size=n_slides, replace=True)
        boot[i] = cohort_stat_from_slides(sample)
    boot = boot[np.isfinite(boot)]
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    # Drop-unmatched ADDITIVE SENSITIVITY bound on H<0.3:
    # If every dropped cell were reinserted as a heterophilic (H_v < 0.3) node, what would
    # the pooled fraction become? This is a LOWER bound on the true worst case because
    # reinserted cells also add edges to currently-kept cells under the adversarial-class
    # assumption, which could DEMOTE some kept cells below 0.3 (back-reaction not modelled).
    # Reported as additive sensitivity, NOT a true ceiling.
    total_dropped = sum(t["n_dropped"] for t in per_tile)
    # Worst case bound = (kept_below_03 + total_dropped) / (kept_finite + total_dropped)
    additive_sens_bound = (total_below_03 + total_dropped) / (total_finite + total_dropped) if (total_finite + total_dropped) > 0 else float("nan")
    # Best case bound = (kept_below_03) / (kept_finite + total_dropped) (every dropped was homophilic)
    best_case_frac_03 = total_below_03 / (total_finite + total_dropped) if (total_finite + total_dropped) > 0 else float("nan")
    sensitivity_range = abs(additive_sens_bound - pooled_frac_03), abs(best_case_frac_03 - pooled_frac_03)

    # Distance-stratified summary
    dist_short_mean = dist_band_short_num / dist_band_short_den if dist_band_short_den else float("nan")
    dist_long_mean  = dist_band_long_num  / dist_band_long_den  if dist_band_long_den  else float("nan")
    dist_short_frac_03 = dist_band_short_below03 / dist_band_short_nfinite if dist_band_short_nfinite else float("nan")
    dist_long_frac_03  = dist_band_long_below03  / dist_band_long_nfinite  if dist_band_long_nfinite  else float("nan")

    summary = {
        "cohort": cohort,
        "n_tiles": len(per_tile),
        "n_unique_slides": n_slides,
        "n_finite_total": total_finite,
        "n_dropped_total": total_dropped,
        "drop_rate": total_dropped / (total_finite + total_dropped) if (total_finite + total_dropped) > 0 else float("nan"),
        "class_distribution": {LABEL_MAP[k]: int(all_class_counts[k]) for k in range(4)},
        "baseline_h_sigma_p_sq": baseline_h,
        "pooled_per_cell": {
            "H_below_0_3_frac": pooled_frac_03,
            "H_below_0_5_frac": pooled_frac_05,
        },
        "slide_clustered_bootstrap_95ci_H_below_0_3": {
            "point": pointest,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "n_slides": n_slides,
            "n_bootstrap": BOOTSTRAP_N,
        },
        "drop_unmatched_sensitivity_H_below_0_3": {
            "comment": "additive sensitivity bound under adversarial-class assumption; NOT a true upper bound because back-reaction on kept cells is not modelled",
            "best_case_lower_bound": best_case_frac_03,
            "observed_pooled": pooled_frac_03,
            "additive_sensitivity_bound": additive_sens_bound,
            "max_swing": max(sensitivity_range),
        },
        "distance_stratified_H_node": {
            "short_edges_le_20um": {
                "n_finite": dist_band_short_nfinite,
                "mean_H": dist_short_mean,
                "frac_below_03": dist_short_frac_03,
            },
            "long_edges_20_60um": {
                "n_finite": dist_band_long_nfinite,
                "mean_H": dist_long_mean,
                "frac_below_03": dist_long_frac_03,
            },
        },
    }
    out_path = OUT_ROOT / cohort / "followup_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[DONE] {cohort} -> {out_path}  ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    for cohort in sys.argv[1:] or ["bach", "breakhis", "bracs"]:
        analyse(cohort)
