#!/usr/bin/env python3
# Batch Effect Analysis for Histopathology Foundation Model Embeddings
#
# python batch_effect_analysis.py --no-cache # skip embedding cache

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import umap

    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    warnings.warn(
        "umap-learn not installed; UMAP plots will be skipped.  "
        "Install with:  pip install umap-learn"
    )

try:
    import torch

    HAS_TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH_CUDA = False

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kw):
        return it


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration — edit these paths / maps when switching to a different dataset
# ═══════════════════════════════════════════════════════════════════════════════

def _data_root():
    """TCGA-BRCA embeddings + labels. Set BRCA_DATA_ROOT to point at your copy."""
    root = os.environ.get("BRCA_DATA_ROOT")
    if not root:
        # Relative to this checkout so the fallback is at least local, rather
        # than an absolute path that only exists on one machine.
        root = Path(__file__).resolve().parents[2] / "data" / "TCGA" / "BRCA"
        print(f"[WARN] BRCA_DATA_ROOT not set, falling back to {root}", file=sys.stderr)
    return Path(root)


DATA_ROOT = _data_root()

EMBEDDING_CONFIGS = {
    "DINOv2": {"path": DATA_ROOT / "DINO_ViTs_224_features", "dim": 384},
    "MAE":    {"path": DATA_ROOT / "MAE_ViTs_224_features",  "dim": 384},
    "GrapHist": {
        "path": DATA_ROOT / "graphist",
        "dim":  512,
    },
}

LABELS_CSV = DATA_ROOT / "sample_labels.csv"

# Map raw histological labels → grouped subtypes.
# Everything not listed maps to "Other".
SUBTYPE_MAP = {
    "Infiltrating duct carcinoma, NOS": "IDC",
    "Lobular carcinoma, NOS": "ILC",
}

SUBTYPE_COLORS = {"IDC": "#E64B35", "ILC": "#4DBBD5", "Other": "#00A087"}
RANDOM_SEED = 42


# ═══════════════════════════════════════════════════════════════════════════════
# LISI — Local Inverse Simpson's Index
#
# Reference algorithm:
#   Korsunsky et al., Nature Methods 2019, Supplementary Methods §2.
#   Code reference: harmonypy/lisi.py (immunogenomics/LISI)
#
# For each sample i with k = 3·perplexity nearest neighbors:
#   1. Binary-search for Gaussian kernel bandwidth β so that the
#      Shannon entropy of the neighbour weights equals log(perplexity).
#   2. Softmax-weight neighbours:  p_j = exp(-d_ij · β) / Σ exp(-d_ik · β)
#   3. Group probabilities by category c and compute Simpson's index:
#        S_i = Σ_c (Σ_{j ∈ c} p_j)²
#   4. LISI_i = 1 / S_i   (effective number of categories locally)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_lisi(
    X: np.ndarray,
    metadata: pd.DataFrame,
    label_cols: list[str],
    perplexity: float = 30,
) -> np.ndarray:
    """Per-sample LISI for one or more categorical label columns.

    Dispatches to a GPU-batched implementation (PyTorch CUDA) when
    available, otherwise falls back to a CPU loop.

    Parameters
    ----------
    X : (n_samples, n_features)
    metadata : DataFrame containing columns in *label_cols*
    label_cols : column names to compute LISI for
    perplexity : effective neighbourhood size (default 30)

    Returns
    -------
    (n_samples, len(label_cols))  array of LISI scores
    """
    if HAS_TORCH_CUDA:
        return _lisi_gpu(X, metadata, label_cols, perplexity)
    return _lisi_cpu(X, metadata, label_cols, perplexity)


# ── GPU-batched LISI (PyTorch CUDA) ──────────────────────────────────────────


def _lisi_gpu(
    X: np.ndarray,
    metadata: pd.DataFrame,
    label_cols: list[str],
    perplexity: float,
) -> np.ndarray:
    """Fully batched LISI on GPU.

    The binary search for all n samples runs in parallel as element-wise
    tensor ops.  Simpson's index is computed via ``scatter_add`` — no
    Python loops over samples.
    """
    device = torch.device("cuda")
    n = X.shape[0]
    k = min(int(3 * perplexity), n - 1)
    log_perp = np.log(perplexity)

    # k-NN on CPU (sklearn) — fast enough for slide-level counts
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=-1)
    nn.fit(X)
    dists_np, idxs_np = nn.kneighbors(X)
    dists_np, idxs_np = dists_np[:, 1:], idxs_np[:, 1:]

    D = torch.from_numpy(dists_np).float().to(device)           # (n, k)

    # ── batched binary search for kernel bandwidth β ──
    beta = torch.ones(n, device=device)
    lo   = torch.full((n,), -float("inf"), device=device)
    hi   = torch.full((n,),  float("inf"), device=device)

    for _ in range(50):
        logits = -D * beta.unsqueeze(1)                          # (n, k)
        log_Z  = torch.logsumexp(logits, dim=1)                  # (n,)
        P      = torch.exp(logits - log_Z.unsqueeze(1))          # (n, k)
        H      = log_Z + beta * (D * P).sum(dim=1)               # (n,)

        diff   = H - log_perp
        done   = diff.abs() < 1e-5
        if done.all():
            break

        spread = (diff > 0) & ~done          # too spread → increase β
        peaked = (diff <= 0) & ~done          # too peaked → decrease β
        old    = beta.clone()

        lo = torch.where(spread, old, lo)
        hi = torch.where(peaked, old, hi)

        hi_inf    = hi == float("inf")
        lo_neginf = lo == -float("inf")

        new = old.clone()
        new = torch.where(spread &  hi_inf,    old * 2,          new)
        new = torch.where(spread & ~hi_inf,    (old + hi) / 2,   new)
        new = torch.where(peaked &  lo_neginf, old / 2,          new)
        new = torch.where(peaked & ~lo_neginf, (old + lo) / 2,   new)
        beta = new

    # ── final softmax probabilities with converged β ──
    logits = -D * beta.unsqueeze(1)
    log_Z  = torch.logsumexp(logits, dim=1)
    P      = torch.exp(logits - log_Z.unsqueeze(1))              # (n, k)

    # ── Simpson's index per label column (vectorised scatter_add) ──
    lisi = np.zeros((n, len(label_cols)))
    for j, col in enumerate(label_cols):
        cat   = pd.Categorical(metadata[col])
        codes = np.asarray(cat.codes)
        n_c   = len(cat.categories)

        codes_nbr = codes[idxs_np]                               # (n, k)
        codes_t   = torch.from_numpy(codes_nbr).long().to(device)

        p_per_cat = torch.zeros(n, n_c, device=device, dtype=P.dtype)
        p_per_cat.scatter_add_(1, codes_t, P)
        simpson   = (p_per_cat ** 2).sum(dim=1)                   # (n,)
        lisi[:, j] = (1.0 / simpson).cpu().numpy()

    return lisi


# ── CPU fallback ─────────────────────────────────────────────────────────────


def _lisi_cpu(
    X: np.ndarray,
    metadata: pd.DataFrame,
    label_cols: list[str],
    perplexity: float,
) -> np.ndarray:
    """Per-sample LISI on CPU (numpy loop)."""
    n = X.shape[0]
    k = min(int(3 * perplexity), n - 1)
    log_perp = np.log(perplexity)

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=-1)
    nn.fit(X)
    dists, idxs = nn.kneighbors(X)
    dists, idxs = dists[:, 1:], idxs[:, 1:]

    coded: list[np.ndarray] = []
    n_cats: list[int] = []
    for col in label_cols:
        cat = pd.Categorical(metadata[col])
        coded.append(np.asarray(cat.codes))
        n_cats.append(len(cat.categories))

    lisi = np.zeros((n, len(label_cols)))

    for i in tqdm(range(n), desc="    LISI", leave=False):
        d = dists[i]

        beta, lo, hi = 1.0, -np.inf, np.inf
        for _ in range(50):
            logits = -d * beta
            log_Z = logsumexp(logits)
            p = np.exp(logits - log_Z)
            H = log_Z + beta * d.dot(p)
            if abs(H - log_perp) < 1e-5:
                break
            if H > log_perp:
                lo = beta
                beta = 2 * beta if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = beta / 2 if lo == -np.inf else (beta + lo) / 2

        nbr = idxs[i]
        for j, codes in enumerate(coded):
            nbr_c = codes[nbr]
            simpson = 0.0
            for c in range(n_cats[j]):
                s = p[nbr_c == c].sum()
                simpson += s * s
            lisi[i, j] = 1.0 / simpson

    return lisi


def scale_ilisi(median: float, n_batches: int) -> float:
    """Rescale median iLISI to [0, 1].  1 = perfect batch mixing."""
    return (median - 1) / max(n_batches - 1, 1)


def scale_clisi(median: float, n_labels: int) -> float:
    """Rescale median cLISI to [0, 1].  1 = perfect bio preservation."""
    return (n_labels - median) / max(n_labels - 1, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_metadata(path: Path) -> pd.DataFrame:
    """Load sample_labels.csv and derive hospital / grouped subtype."""
    df = pd.read_csv(path)
    df["subtype"]  = df["label"].map(lambda x: SUBTYPE_MAP.get(x, "Other"))
    # TCGA barcode: TCGA-{TSS}-{Participant}-{Sample}-{Portion}-{Plate}.{UUID}
    #   TSS (field index 1) = Tissue Source Site = hospital / institution
    df["hospital"] = df["sample_id"].str.split("-").str[1]
    df["patient"]  = df["sample_id"].str.split("-").str[:3].str.join("-")
    return df


def load_slide_embeddings(
    name: str,
    cfg: dict,
    sample_ids: list[str],
    cache_dir: Path | None,
) -> np.ndarray:
    """Read per-slide H5 files, mean-pool patches/nodes → (n, dim).

    Each H5 file stores key ``"embeddings"`` with shape
    (n_patches_or_nodes, dim).  Mean-pooling yields one vector per slide.

    Embeddings are cached as compressed .npz after first load so that
    subsequent runs skip the expensive H5 I/O.
    """
    # ── try cache ──
    if cache_dir is not None:
        cp = cache_dir / f"{name}.npz"
        if cp.exists():
            d = np.load(cp)
            cached_ids = list(d["ids"])
            if set(sample_ids) <= set(cached_ids):
                lu = {s: i for i, s in enumerate(cached_ids)}
                print(f"    {name}: loaded from cache")
                return d["emb"][[lu[s] for s in sample_ids]]

    # ── build  sample_id → h5 path  lookup across train/test splits ──
    base = cfg["path"]
    h5map: dict[str, Path] = {}
    for split in ("train", "test"):
        sd = base / split
        if not sd.exists():
            continue
        for entry in os.listdir(sd):
            if entry.startswith("TCGA"):
                h5map[entry] = sd / entry / "embeddings.h5"

    # ── load & mean-pool ──
    emb = np.zeros((len(sample_ids), cfg["dim"]), dtype=np.float32)
    missing = 0
    for i, sid in enumerate(tqdm(sample_ids, desc=f"    {name}", leave=False)):
        fp = h5map.get(sid)
        if fp is None or not fp.exists():
            missing += 1
            continue
        with h5py.File(fp, "r") as f:
            emb[i] = f["embeddings"][:].mean(axis=0)
    if missing:
        print(f"[WARN] load_slide_embeddings[{name}]: expected={len(sample_ids)} slides present, "
              f"got={missing} missing, fallback=zero-vector for missing slides", flush=True)

    # ── write cache ──
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, emb=emb, ids=np.array(sample_ids))
    return emb


# ═══════════════════════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════════════════════


def _hospital_cmap(hospitals: np.ndarray) -> dict:
    """Assign visually distinct colours to each hospital code."""
    uniq = sorted(set(hospitals))
    cm = plt.cm.gist_ncar
    return {h: cm(i / max(len(uniq) - 1, 1)) for i, h in enumerate(uniq)}


def _scatter(ax, xy, labels, cmap, title, s=12, alpha=0.65):
    for cat in sorted(cmap):
        m = labels == cat
        if not m.any():
            continue
        ax.scatter(
            xy[m, 0], xy[m, 1],
            c=[cmap[cat]], s=s, alpha=alpha,
            edgecolors="none", rasterized=True,
        )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])


def fig_embeddings(results: dict, meta: pd.DataFrame, out: Path):
    """3 rows (models) × 4 cols: PCA / UMAP  ×  subtype / hospital."""
    models = list(results)
    has_umap = "umap_2d" in results[models[0]]
    nc = 4 if has_umap else 2
    fig, axes = plt.subplots(
        len(models), nc, figsize=(5 * nc, 4.5 * len(models))
    )
    if len(models) == 1:
        axes = axes[np.newaxis]

    subs  = meta["subtype"].values
    hosps = meta["hospital"].values
    hc    = _hospital_cmap(hosps)

    for i, m in enumerate(models):
        r  = results[m]
        ve = r["var_explained"]
        _scatter(
            axes[i, 0], r["pca_2d"], subs, SUBTYPE_COLORS,
            f"{m} — PCA by subtype\n(PC1 {ve[0]:.1f}%, PC2 {ve[1]:.1f}%)",
        )
        _scatter(
            axes[i, 1], r["pca_2d"], hosps, hc,
            f"{m} — PCA by hospital",
        )
        if has_umap:
            _scatter(
                axes[i, 2], r["umap_2d"], subs, SUBTYPE_COLORS,
                f"{m} — UMAP by subtype",
            )
            _scatter(
                axes[i, 3], r["umap_2d"], hosps, hc,
                f"{m} — UMAP by hospital",
            )

    # subtype legend (bottom-left)
    sh = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=c, markersize=7, label=l)
        for l, c in SUBTYPE_COLORS.items()
    ]
    fig.legend(
        handles=sh, loc="lower left", ncol=3, fontsize=9,
        title="Subtype", bbox_to_anchor=(0.01, -0.01),
    )

    # hospital legend — top 10 by sample count (bottom-right)
    top = meta["hospital"].value_counts().head(10).index
    hh = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=hc[h], markersize=7, label=h)
        for h in top
    ]
    fig.legend(
        handles=hh, loc="lower right", ncol=5, fontsize=8,
        title="Hospital TSS (top 10)", bbox_to_anchor=(0.99, -0.01),
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"embedding_plots.{ext}", dpi=200, bbox_inches="tight"
        )
    plt.close(fig)
    print(f"  → {out / 'embedding_plots.png'}")


def fig_lisi_distributions(results: dict, out: Path):
    """Violin plots of per-sample iLISI / cLISI across models."""
    models = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    colors = list(SUBTYPE_COLORS.values())

    for ax, key, title in [
        (axes[0], "ilisi", "iLISI  (batch mixing — higher is better)"),
        (axes[1], "clisi", "cLISI  (bio purity — lower is better)"),
    ]:
        data = [results[m][key] for m in models]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for j, body in enumerate(parts["bodies"]):
            body.set_facecolor(colors[j % len(colors)])
            body.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        ax.set_xticks(range(1, len(models) + 1), models)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("LISI")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"lisi_distributions.{ext}", dpi=200, bbox_inches="tight"
        )
    plt.close(fig)
    print(f"  → {out / 'lisi_distributions.png'}")


def fig_metrics_bars(mdf: pd.DataFrame, out: Path):
    """Bar chart comparing summary metrics across models."""
    models = mdf["model"].values
    specs = [
        ("scaled_iLISI",        "Scaled iLISI\n(↑ better mixing)"),
        ("scaled_cLISI",        "Scaled cLISI\n(↑ better preservation)"),
        ("silhouette_subtype",  "Silhouette (subtype)\n(↑ better)"),
        ("silhouette_hospital", "Silhouette (hospital)\n(↓ better)"),
    ]
    colors = list(SUBTYPE_COLORS.values())
    fig, axes = plt.subplots(1, len(specs), figsize=(4 * len(specs), 4))

    for j, (col, lab) in enumerate(specs):
        vals = mdf[col].values
        bars = axes[j].bar(
            models, vals, color=colors[: len(models)], edgecolor="k", lw=0.5
        )
        axes[j].set_ylabel(lab, fontsize=9)
        for b, v in zip(bars, vals):
            axes[j].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9,
            )
        axes[j].set_ylim(bottom=min(0, vals.min() - 0.05))

    fig.suptitle("Batch Effect Metrics — Model Comparison", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"metrics_comparison.{ext}", dpi=200, bbox_inches="tight"
        )
    plt.close(fig)
    print(f"  → {out / 'metrics_comparison.png'}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--perplexity", type=int, default=30,
                    help="LISI perplexity (default: 30)")
    ap.add_argument("--n-pca", type=int, default=50,
                    help="PCA components for LISI / UMAP (default: 50)")
    ap.add_argument("--no-cache", action="store_true",
                    help="Disable slide-level embedding cache")
    ap.add_argument("--output-dir", type=str,
                    default=str(Path(__file__).resolve().parent
                                / "batch_effect_results"))
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = None if args.no_cache else out / "cache"

    # ── device info ────────────────────────────────────────────────────────
    if HAS_TORCH_CUDA:
        print(f"CUDA available — LISI will run on GPU ({torch.cuda.get_device_name()})")
    else:
        print("CUDA not available — LISI will run on CPU")

    # ── metadata ──────────────────────────────────────────────────────────
    print("Loading metadata …")
    meta = load_metadata(LABELS_CSV)
    sids = meta["sample_id"].tolist()
    n_hosp = meta["hospital"].nunique()
    n_sub  = meta["subtype"].nunique()
    print(f"  {len(sids)} samples · {n_hosp} hospitals · "
          f"subtypes: {dict(meta['subtype'].value_counts())}")

    # ── embeddings ────────────────────────────────────────────────────────
    print("\nLoading & mean-pooling slide embeddings …")
    raw: dict[str, np.ndarray] = {}
    for name, cfg in EMBEDDING_CONFIGS.items():
        raw[name] = load_slide_embeddings(name, cfg, sids, cache)
        # Sanity check: no all-zero rows (would indicate missing data)
        n_zero = np.all(raw[name] == 0, axis=1).sum()
        if n_zero:
            print(f"[WARN] embeddings[{name}]: expected=no all-zero slide vectors, "
                  f"got={n_zero} all-zero, fallback=kept as-is (origin vectors enter PCA/LISI)", flush=True)

    # ── PCA ───────────────────────────────────────────────────────────────
    n_comp = args.n_pca
    print(f"\nPCA ({n_comp} components) …")
    results: dict[str, dict] = {}
    for name, emb in raw.items():
        nc = min(n_comp, *emb.shape)
        pca = PCA(n_components=nc, random_state=RANDOM_SEED)
        pc = pca.fit_transform(emb)
        ve = pca.explained_variance_ratio_ * 100
        results[name] = {
            "pca": pc,
            "pca_2d": pc[:, :2],
            "var_explained": ve,
        }
        print(f"  {name}: PC1 {ve[0]:.1f}%  PC2 {ve[1]:.1f}%  "
              f"top-{nc} cumul {ve.sum():.1f}%")

    # ── UMAP ──────────────────────────────────────────────────────────────
    if HAS_UMAP:
        print("\nUMAP (on PCA space) …")
        for name in results:
            reducer = umap.UMAP(
                n_neighbors=15, min_dist=0.1, n_components=2,
                random_state=RANDOM_SEED, metric="euclidean",
            )
            results[name]["umap_2d"] = reducer.fit_transform(
                results[name]["pca"]
            )
            print(f"  {name}: done")

    # ── metrics ───────────────────────────────────────────────────────────
    perp = args.perplexity
    print(f"\nComputing metrics (perplexity={perp}) …")
    rows: list[dict] = []

    for name in results:
        pc = results[name]["pca"]
        print(f"\n  [{name}]")

        # — full-dataset iLISI & cLISI —
        lisi = compute_lisi(pc, meta, ["hospital", "subtype"], perp)
        il, cl = lisi[:, 0], lisi[:, 1]
        results[name]["ilisi"] = il
        results[name]["clisi"] = cl

        si = scale_ilisi(float(np.median(il)), n_hosp)
        sc = scale_clisi(float(np.median(cl)), n_sub)

        # — silhouette scores —
        sil_sub = float(silhouette_score(pc, meta["subtype"]))
        sil_hos = float(silhouette_score(pc, meta["hospital"]))

        print(f"    iLISI   median {np.median(il):.3f}   scaled {si:.3f}")
        print(f"    cLISI   median {np.median(cl):.3f}   scaled {sc:.3f}")
        print(f"    Silhouette  subtype {sil_sub:.3f}   hospital {sil_hos:.3f}")

        row: dict = {
            "model":              name,
            "median_iLISI":       round(float(np.median(il)), 4),
            "scaled_iLISI":       round(si, 4),
            "median_cLISI":       round(float(np.median(cl)), 4),
            "scaled_cLISI":       round(sc, 4),
            "silhouette_subtype": round(sil_sub, 4),
            "silhouette_hospital":round(sil_hos, 4),
        }

        # — within-subtype iLISI (controls for batch–biology confound) —
        # Only computed for subtypes with ≥ 30 samples.
        # Perplexity is capped so that k = 3·perp stays below subset size.
        for st in ("IDC", "ILC", "Other"):
            mask = meta["subtype"].values == st
            ns = int(mask.sum())
            if ns < 30:
                continue
            sub_perp = min(perp, (ns - 1) // 3)
            sub_meta = meta[mask].reset_index(drop=True)
            nh = sub_meta["hospital"].nunique()
            sub_lisi = compute_lisi(pc[mask], sub_meta, ["hospital"], sub_perp)
            ws = scale_ilisi(float(np.median(sub_lisi[:, 0])), nh)
            row[f"within_{st}_scaled_iLISI"] = round(ws, 4)
            print(f"    Within-{st}: scaled_iLISI {ws:.3f}  "
                  f"(n={ns}, hosp={nh}, perp={sub_perp})")

        rows.append(row)

    mdf = pd.DataFrame(rows)
    mdf.to_csv(out / "metrics.csv", index=False)

    # per-sample LISI for downstream investigation
    lisi_out = meta[["sample_id", "subtype", "hospital"]].copy()
    for name in results:
        lisi_out[f"{name}_iLISI"] = results[name]["ilisi"]
        lisi_out[f"{name}_cLISI"] = results[name]["clisi"]
    lisi_out.to_csv(out / "per_sample_lisi.csv", index=False)

    # ── figures ───────────────────────────────────────────────────────────
    print("\nGenerating figures …")
    fig_embeddings(results, meta, out)
    fig_lisi_distributions(results, out)
    fig_metrics_bars(mdf, out)

    # ── summary ───────────────────────────────────────────────────────────
    sep = "═" * 65
    print(f"\n{sep}")
    print("RESULTS")
    print(sep)
    print(mdf.to_string(index=False))
    print()
    print("Interpretation:")
    print("  scaled_iLISI       ↑  hospitals well-mixed (less batch effect)")
    print("  scaled_cLISI       ↑  cancer subtypes well-preserved")
    print("  silhouette_subtype ↑  biology drives embedding structure")
    print("  silhouette_hospital↓  batch does NOT drive structure")
    print(f"\nAll outputs → {out}")


if __name__ == "__main__":
    main()
