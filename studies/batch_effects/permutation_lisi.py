#!/usr/bin/env python3
# Permutation Test for Batch Effect Significance
#
# python permutation_lisi.py --n-perm 1000 --perplexity 30

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

# Shared configuration from the main analysis module
from batch_effect_analysis import (
    EMBEDDING_CONFIGS,
    LABELS_CSV,
    RANDOM_SEED,
    load_metadata,
    load_slide_embeddings,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Kernel weight computation  (done ONCE per model)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_kernel_weights_cpu(X: np.ndarray, perplexity: float = 30):
    """Compute kNN + Gaussian kernel probabilities (CPU loop).

    Returns
    -------
    P    : (n, k)   softmax neighbour probabilities
    idxs : (n, k)   neighbour indices
    """
    n = X.shape[0]
    k = min(int(3 * perplexity), n - 1)
    log_perp = np.log(perplexity)

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=-1)
    nn.fit(X)
    dists, idxs = nn.kneighbors(X)
    dists, idxs = dists[:, 1:], idxs[:, 1:]

    P = np.zeros((n, k), dtype=np.float64)
    for i in tqdm(range(n), desc="    Kernel weights", leave=False):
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
        P[i] = p
    return P, idxs


def compute_kernel_weights_gpu(X: np.ndarray, perplexity: float = 30):
    """Batched kernel weight computation on GPU."""
    device = torch.device("cuda")
    n = X.shape[0]
    k = min(int(3 * perplexity), n - 1)
    log_perp = np.log(perplexity)

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=-1)
    nn.fit(X)
    dists_np, idxs_np = nn.kneighbors(X)
    dists_np, idxs_np = dists_np[:, 1:], idxs_np[:, 1:]

    D = torch.from_numpy(dists_np).float().to(device)
    beta = torch.ones(n, device=device)
    lo = torch.full((n,), -float("inf"), device=device)
    hi = torch.full((n,), float("inf"), device=device)

    for _ in range(50):
        logits = -D * beta.unsqueeze(1)
        log_Z = torch.logsumexp(logits, dim=1)
        P = torch.exp(logits - log_Z.unsqueeze(1))
        H = log_Z + beta * (D * P).sum(dim=1)
        diff = H - log_perp
        done = diff.abs() < 1e-5
        if done.all():
            break
        spread = (diff > 0) & ~done
        peaked = (diff <= 0) & ~done
        old = beta.clone()
        lo = torch.where(spread, old, lo)
        hi = torch.where(peaked, old, hi)
        new = old.clone()
        new = torch.where(spread & (hi == float("inf")), old * 2, new)
        new = torch.where(spread & (hi != float("inf")), (old + hi) / 2, new)
        new = torch.where(peaked & (lo == -float("inf")), old / 2, new)
        new = torch.where(peaked & (lo != -float("inf")), (old + lo) / 2, new)
        beta = new

    logits = -D * beta.unsqueeze(1)
    log_Z = torch.logsumexp(logits, dim=1)
    P = torch.exp(logits - log_Z.unsqueeze(1))
    return P.cpu().numpy().astype(np.float64), idxs_np


def compute_kernel_weights(X: np.ndarray, perplexity: float = 30):
    if HAS_TORCH_CUDA:
        return compute_kernel_weights_gpu(X, perplexity)
    return compute_kernel_weights_cpu(X, perplexity)


# ═══════════════════════════════════════════════════════════════════════════════
# Vectorised Simpson's index  (called once per permutation — must be fast)
# ═══════════════════════════════════════════════════════════════════════════════


def lisi_from_weights(
    P: np.ndarray, idxs: np.ndarray, codes: np.ndarray, n_cats: int,
) -> np.ndarray:
    """Compute LISI from pre-computed kernel weights.  Fully vectorised.

    Parameters
    ----------
    P     : (n, k)  softmax probabilities
    idxs  : (n, k)  neighbour indices
    codes : (n,)    integer category codes for ALL samples
    n_cats: int     number of categories

    Returns
    -------
    (n,)  LISI per sample
    """
    nbr_codes = codes[idxs]                                    # (n, k)
    one_hot = np.eye(n_cats, dtype=P.dtype)[nbr_codes]         # (n, k, n_cats)
    p_per_cat = np.einsum("ij,ijc->ic", P, one_hot)           # (n, n_cats)
    simpson = (p_per_cat ** 2).sum(axis=1)                     # (n,)
    return 1.0 / simpson


def lisi_from_weights_gpu(
    P: np.ndarray, idxs: np.ndarray, codes: np.ndarray, n_cats: int,
) -> np.ndarray:
    """GPU-accelerated LISI via scatter_add."""
    device = torch.device("cuda")
    n = P.shape[0]
    nbr_codes = codes[idxs]
    P_t = torch.from_numpy(P).float().to(device)
    codes_t = torch.from_numpy(nbr_codes).long().to(device)
    p_per_cat = torch.zeros(n, n_cats, device=device, dtype=P_t.dtype)
    p_per_cat.scatter_add_(1, codes_t, P_t)
    simpson = (p_per_cat ** 2).sum(dim=1)
    return (1.0 / simpson).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# Permutation test
# ═══════════════════════════════════════════════════════════════════════════════


def permutation_test(
    P: np.ndarray,
    idxs: np.ndarray,
    codes: np.ndarray,
    n_cats: int,
    n_perm: int = 1000,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Permutation test for LISI significance.

    Returns
    -------
    observed_lisi : (n,)       per-sample LISI with true labels
    null_medians  : (n_perm,)  median LISI per permutation (shuffled labels)
    """
    lisi_fn = lisi_from_weights_gpu if HAS_TORCH_CUDA else lisi_from_weights

    observed = lisi_fn(P, idxs, codes, n_cats)

    rng = np.random.RandomState(seed)
    null_medians = np.zeros(n_perm)
    for i in tqdm(range(n_perm), desc="    Permutations", leave=False):
        shuffled = rng.permutation(codes)
        null_medians[i] = np.median(lisi_fn(P, idxs, shuffled, n_cats))

    return observed, null_medians


# ═══════════════════════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════════════════════


def _plot_null(ax, obs_med, null_meds, model, label):
    """Histogram of null distribution with observed value."""
    ax.hist(
        null_meds, bins=50, alpha=0.7, color="steelblue",
        edgecolor="white", label="Null (shuffled)",
    )
    ax.axvline(
        obs_med, color="red", lw=2, ls="--",
        label=f"Observed ({obs_med:.3f})",
    )
    null_mean = np.mean(null_meds)
    ax.axvline(
        null_mean, color="gray", lw=1, ls=":",
        label=f"Null mean ({null_mean:.3f})",
    )

    p = float(np.mean(null_meds <= obs_med))

    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    ax.set_title(
        f"{model} — {label}\np = {p:.4f}  {sig}", fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=8)
    ax.set_xlabel(f"Median {label}")
    ax.set_ylabel("Count")
    return p


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--n-perm", type=int, default=1000,
                    help="Number of permutations (default: 1000)")
    ap.add_argument("--perplexity", type=int, default=30)
    ap.add_argument("--n-pca", type=int, default=50)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--output-dir", type=str,
                    default=str(Path(__file__).resolve().parent
                                / "batch_effect_results"))
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = None if args.no_cache else out / "cache"

    if HAS_TORCH_CUDA:
        print(f"CUDA available — using GPU ({torch.cuda.get_device_name()})")
    else:
        print("CUDA not available — using CPU")

    # ── metadata ──────────────────────────────────────────────────────────
    print("Loading metadata …")
    meta = load_metadata(LABELS_CSV)
    sids = meta["sample_id"].tolist()

    hosp_cat = pd.Categorical(meta["hospital"])
    hosp_codes = np.asarray(hosp_cat.codes)
    n_hosp = len(hosp_cat.categories)

    sub_cat = pd.Categorical(meta["subtype"])
    sub_codes = np.asarray(sub_cat.codes)
    n_sub = len(sub_cat.categories)

    print(f"  {len(sids)} samples · {n_hosp} hospitals · {n_sub} subtypes")

    # ── embeddings ────────────────────────────────────────────────────────
    print("\nLoading embeddings …")
    raw = {}
    for name, cfg in EMBEDDING_CONFIGS.items():
        raw[name] = load_slide_embeddings(name, cfg, sids, cache)

    # ── PCA ───────────────────────────────────────────────────────────────
    print(f"\nPCA ({args.n_pca} components) …")
    pca_embs = {}
    for name, emb in raw.items():
        nc = min(args.n_pca, *emb.shape)
        pca = PCA(n_components=nc, random_state=RANDOM_SEED)
        pca_embs[name] = pca.fit_transform(emb)

    # ── permutation tests ─────────────────────────────────────────────────
    n_perm = args.n_perm
    perp = args.perplexity
    print(f"\nPermutation tests ({n_perm} permutations, perplexity={perp}) …")

    models = list(EMBEDDING_CONFIGS.keys())
    results: dict[str, dict] = {}

    for model in models:
        print(f"\n  [{model}]")
        pc = pca_embs[model]

        print("    Computing kernel weights (once) …")
        P, idxs = compute_kernel_weights(pc, perp)

        print("    iLISI permutation …")
        obs_il, null_il = permutation_test(P, idxs, hosp_codes, n_hosp, n_perm)

        print("    cLISI permutation …")
        obs_cl, null_cl = permutation_test(P, idxs, sub_codes, n_sub, n_perm)

        obs_il_med = float(np.median(obs_il))
        obs_cl_med = float(np.median(obs_cl))
        p_il = float(np.mean(null_il <= obs_il_med))
        p_cl = float(np.mean(null_cl <= obs_cl_med))

        results[model] = dict(
            obs_il=obs_il, null_il=null_il, obs_il_med=obs_il_med, p_il=p_il,
            obs_cl=obs_cl, null_cl=null_cl, obs_cl_med=obs_cl_med, p_cl=p_cl,
        )

        print(f"    iLISI: observed {obs_il_med:.3f}  "
              f"null mean {np.mean(null_il):.3f}  p = {p_il:.4f}")
        print(f"    cLISI: observed {obs_cl_med:.3f}  "
              f"null mean {np.mean(null_cl):.3f}  p = {p_cl:.4f}")

    # ── figures ───────────────────────────────────────────────────────────
    print("\nGenerating figures …")
    fig, axes = plt.subplots(len(models), 2, figsize=(10, 4 * len(models)))
    if len(models) == 1:
        axes = axes[np.newaxis]

    rows = []
    for i, model in enumerate(models):
        r = results[model]
        p_il = _plot_null(axes[i, 0], r["obs_il_med"], r["null_il"],
                          model, "iLISI")
        p_cl = _plot_null(axes[i, 1], r["obs_cl_med"], r["null_cl"],
                          model, "cLISI")
        rows.append({
            "model": model,
            "observed_iLISI": round(r["obs_il_med"], 4),
            "null_mean_iLISI": round(float(np.mean(r["null_il"])), 4),
            "p_iLISI": round(p_il, 4),
            "batch_effect": "YES" if p_il < 0.05 else "NO",
            "observed_cLISI": round(r["obs_cl_med"], 4),
            "null_mean_cLISI": round(float(np.mean(r["null_cl"])), 4),
            "p_cLISI": round(p_cl, 4),
            "bio_preserved": "YES" if p_cl < 0.05 else "NO",
        })

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"permutation_test.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out / 'permutation_test.png'}")

    mdf = pd.DataFrame(rows)
    mdf.to_csv(out / "permutation_results.csv", index=False)

    # ── summary ───────────────────────────────────────────────────────────
    sep = "═" * 70
    print(f"\n{sep}")
    print("PERMUTATION TEST RESULTS")
    print(sep)
    print(mdf.to_string(index=False))
    print()
    print("Interpretation:")
    print("  iLISI observed << null  →  embeddings cluster by hospital (batch effect)")
    print("  cLISI observed << null  →  embeddings preserve cancer subtype (good)")
    print("  p < 0.05 = statistically significant")
    print(f"\nOutputs → {out}")


if __name__ == "__main__":
    main()
