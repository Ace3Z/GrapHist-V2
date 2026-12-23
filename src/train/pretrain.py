import os
import json
import torch
import wandb
import argparse
import numpy as np
import pandas as pd

from sklearn.decomposition import IncrementalPCA
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool

from models import build_model
from utils import (
    seed_worker,
    set_random_seed,
    split_data,
    create_optimizer,
    load_checkpoint,
    save_checkpoint,
    GracefulKiller,
    GraphDataset,
    NormalizeData,
    AddVirtualNode,
)


def str2bool(v):
    """Proper boolean parsing for argparse (type=bool is broken)."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def get_args():

    parser = argparse.ArgumentParser()

    # Dataset and seed
    parser.add_argument("--dataset", type=str, default="TCGA_BRCA")
    parser.add_argument("--seed", type=int, default=0)

    # Small-scale subsampling of the (huge) pretraining set so a quick run can
    # be monitored for embedding collapse (PCA) before committing to days of
    # full pretraining. Applied deterministically (seeded) to train AND val.
    #   --subsample_n   : keep at most N graphs per split (0 = disabled).
    #   --subsample_frac: keep this fraction of each split (1.0 = all).
    # subsample_n takes precedence over subsample_frac when > 0.
    parser.add_argument("--subsample_n", type=int, default=0)
    parser.add_argument("--subsample_frac", type=float, default=1.0)
    # Column in sample_labels_rich.csv to stratify the subsample by (preserves
    # subtype balance). Falls back to uniform random if the column is absent.
    parser.add_argument("--stratify_col", type=str, default="label")

    # PCA collapse monitoring. Explained-variance ratio of the top components
    # over val graph embeddings; if pca_1 climbs over training the embedding
    # space is collapsing onto one direction. Log it often on small runs to
    # cut bad configs early.
    #   --pca_every       : compute/log PCA every N epochs (1 = every epoch).
    #   --pca_max_batches : cap val batches gathered for PCA (bounds memory).
    parser.add_argument("--pca_every", type=int, default=10)
    parser.add_argument("--pca_max_batches", type=int, default=50)

    # Paths
    parser.add_argument("--run_name", type=str, default="pretrain_run")
    parser.add_argument("--save_folder", type=str, required=True)
    parser.add_argument("--scale_vals_path", type=str, required=True)
    parser.add_argument("--sample_data_folder", type=str, required=True)
    parser.add_argument("--sample_split_folder", type=str, required=True)

    # Model parameters
    parser.add_argument("--encoder", type=str, default="acm_gin")
    parser.add_argument("--decoder", type=str, default="acm_gin")

    parser.add_argument("--drop_edge_rate", type=float, default=0.0)
    parser.add_argument("--mask_rate", type=float, required=True)
    parser.add_argument("--replace_rate", type=float, required=True)
    parser.add_argument("--node_pooling", type=str, default="mean")
    parser.add_argument("--num_hidden", type=int, required=True)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--batchnorm", type=str2bool, default=False)
    parser.add_argument(
        "--encoder_norm",
        type=str,
        default="none",
        choices=["none", "layer", "graph"],
        help="Between-layer encoder norm on node states: none | layer (LayerNorm) | graph (GraphNorm)",
    )
    # Deprecated boolean alias for --encoder_norm layer (kept for back-compat).
    parser.add_argument("--encoder_layernorm", type=str2bool, default=False)
    parser.add_argument(
        "--input_norm",
        type=str,
        default="none",
        choices=["none", "batch", "layer"],
        help="Learnable normalization of the projected input embedding (encoder stem): none | batch | layer",
    )
    # When False, skip the static json (mean/std) standardization entirely:
    # raw features become both the encoder input and the SCE target. Pair with
    # --input_norm batch so the encoder can cope with the raw input scale.
    parser.add_argument("--normalize_input", type=str2bool, default=True)
    # Robustify the static standardization against cross-dataset transfer:
    #   --input_min_std floors tiny stds so 1/std can't explode (0 = off)
    #   --input_clip bounds standardized values to [-clip, clip] (0 = off)
    parser.add_argument("--input_min_std", type=float, default=0.0)
    parser.add_argument("--input_clip", type=float, default=0.0)
    # When False, edge distance (col 0) is used only as the aggregation weight
    # a_ij (+ degree norm), not fed into the edge feature projection.
    parser.add_argument("--edge_distance_in_proj", type=str2bool, default=True)
    parser.add_argument("--use_virtual_node", type=str2bool, default=True)
    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--loss_fn", type=str, default="sce")
    parser.add_argument("--unif_loss", type=str2bool, default=False)
    parser.add_argument("--unif_reg", type=float, default=5e-4)
    parser.add_argument("--alpha_l", type=float, default=3)
    parser.add_argument("--concat_hidden", type=str2bool, default=True)
    parser.add_argument("--dropout", type=float, default=0.2)

    # VICReg-style anti-collapse regularizer (applied on graph-pooled embeddings
    # during training; 0 = off). See PreModel._vicreg_terms.
    parser.add_argument("--vicreg_var_weight", type=float, default=0.0)
    parser.add_argument("--vicreg_cov_weight", type=float, default=0.0)
    parser.add_argument("--vicreg_gamma", type=float, default=1.0)
    # Effective-dim (participation-ratio) checkpoint selection: additionally save
    # {run_name}_bestdim_checkpoint.pt at the highest-eff-dim epoch among
    # adequately-trained ones (val_loss within effdim_loss_tol of running best,
    # past effdim_warmup epochs). Sidesteps the best-val-loss collapse trap.
    parser.add_argument("--save_by_effdim", type=str2bool, default=False)
    parser.add_argument("--effdim_warmup", type=int, default=5)
    parser.add_argument("--effdim_loss_tol", type=float, default=0.15)

    parser.add_argument("--optimizer", type=str, default="adam")
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--scheduler", type=str2bool, default=False)
    parser.add_argument("--weight_decay", type=float, default=0)

    parser.add_argument("--train", type=str2bool, default=True)
    parser.add_argument("--load_model", type=str2bool, default=False)
    parser.add_argument("--resume_run", type=str2bool, default=False)
    parser.add_argument("--save_model", type=str2bool, default=True)
    parser.add_argument("--logging", type=str2bool, default=True)

    return parser.parse_args()


def subsample_df(df, frac, n, seed, split_name, stratify_col="label"):
    """Deterministically keep a subset of a split's rows for small-scale runs.

    n > 0 caps the split at ~n graphs (takes precedence); otherwise frac < 1.0
    keeps ~frac of each class. Stratified by `stratify_col` so the subtype
    balance of the full set is preserved; falls back to a uniform random draw
    (with a warning) if the column is missing. Selection is seeded so the
    subset is identical across runs -> PCA trajectories stay comparable across
    hyperparameter changes. Returns rows in their original order.
    """
    total = len(df)
    if n > 0:
        # Convert an absolute target to a fraction so per-class sampling can
        # keep the same machinery (total kept ~= n, stratified).
        keep_frac = min(1.0, n / total) if total else 0.0
    elif frac < 1.0:
        keep_frac = frac
    else:
        return df

    if stratify_col in df.columns:
        sampled = df.groupby(stratify_col, group_keys=False).sample(
            frac=keep_frac, random_state=seed
        )
        mode = f"stratified by '{stratify_col}'"
    else:
        print(
            f"  WARNING: stratify column '{stratify_col}' not in "
            f"{list(df.columns)} -> falling back to uniform random subsample"
        )
        sampled = df.sample(frac=keep_frac, random_state=seed)
        mode = "uniform random"

    sampled = sampled.sort_index()  # restore original row order
    print(f"Subsampled {split_name}: {len(sampled)}/{total} graphs ({mode})")
    if stratify_col in df.columns:
        print(f"  class counts: {sampled[stratify_col].value_counts().to_dict()}")
    return sampled


def pretrain(
    model,
    dataloaders,
    optimizer,
    max_epoch,
    device,
    scheduler,
    run_name,
    save_model=True,
    logs=True,
    save_folder=".",
    run_id=None,
    start_epoch=0,
    best_loss=1e8,
    node_pooler="mean",
    killer=None,
    pca_every=10,
    pca_max_batches=50,
    save_by_effdim=False,
    effdim_warmup=5,
    effdim_loss_tol=0.15,
):

    train_loader, val_loader = dataloaders
    best_loss = best_loss
    best_eff_dim = float("-inf")
    log_every_n_batches = 50
    global_step = start_epoch * len(train_loader)

    for epoch in range(start_epoch, max_epoch):
        model.train()
        loss_list = []
        for batch_idx, batch_g in enumerate(train_loader):
            if not killer.kill_now:
                batch_g = batch_g.to(device)

                model.train()
                loss = model(batch_g)

                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

                loss_list.append(loss.item())
                global_step += 1

                if logs and batch_idx % log_every_n_batches == 0:
                    running_loss = np.mean(loss_list[-log_every_n_batches:])
                    wandb.log(
                        {
                            "batch_loss": running_loss,
                            "grad_norm": grad_norm.item(),
                            "epoch": epoch,
                            **{
                                f"loss/{k}": v
                                for k, v in getattr(
                                    model, "last_loss_components", {}
                                ).items()
                            },
                        },
                        step=global_step,
                    )

                if torch.isnan(loss):
                    print(f"NaN loss at epoch {epoch} batch {batch_idx}, "
                          f"x stats: min={batch_g.x.min():.4f}, max={batch_g.x.max():.4f}, has_nan={batch_g.x.isnan().any()}")
                    print(f"  edge_attr stats: min={batch_g.edge_attr.min():.4f}, max={batch_g.edge_attr.max():.4f}, has_nan={batch_g.edge_attr.isnan().any()}")
                    param_nans = sum(1 for p in model.parameters() if p.isnan().any())
                    print(f"  Model params with NaN: {param_nans}/{sum(1 for _ in model.parameters())}")
            else:
                save_checkpoint(
                    os.path.join(save_folder, f"{run_name}_kill_checkpoint.pt"),
                    model,
                    optimizer,
                    epoch,
                    best_loss,
                    run_id,
                )
                exit(1)

        mean_train_loss = np.mean(loss_list)

        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            model.eval()
            val_loss_list = []
            graph_embeddings = []
            for i, batch_g in enumerate(val_loader):
                batch_g = batch_g.to(device)
                loss = model(batch_g)
                val_loss_list.append(loss.item())

                # Gather val graph embeddings for PCA on the scheduled epochs,
                # capped at pca_max_batches to bound memory on the full set.
                if epoch % pca_every == 0 and len(graph_embeddings) < pca_max_batches:
                    node_embedding = model.embed(
                        batch_g.x,
                        batch_g.edge_index,
                        batch_g.edge_attr,
                        batch_g.batch,
                    )

                    if node_pooler == "mean":
                        graph_embedding = (
                            global_mean_pool(node_embedding, batch_g.batch)
                            .detach()
                            .cpu()
                            .numpy()
                        )
                    elif node_pooler == "max":
                        graph_embedding = (
                            global_max_pool(node_embedding, batch_g.batch)
                            .detach()
                            .cpu()
                            .numpy()
                        )
                    elif node_pooler == "sum":
                        graph_embedding = (
                            global_add_pool(node_embedding, batch_g.batch)
                            .detach()
                            .cpu()
                            .numpy()
                        )
                    graph_embeddings.append(graph_embedding)

            mean_val_loss = np.mean(val_loss_list)

        pca_dict = {}
        eff_dim = None
        n_components = 5
        if graph_embeddings:
            graph_embeddings = np.concatenate(graph_embeddings, axis=0)
            num_nan = np.isnan(graph_embeddings).any(axis=1).sum()
            n_samples = graph_embeddings.shape[0]
            print(f"PCA: {n_samples} embeddings, {num_nan} contain NaN, dim={graph_embeddings.shape[1]}")
            if num_nan > 0:
                print(f"  Embedding stats (ignoring NaN): min={np.nanmin(graph_embeddings):.4f}, max={np.nanmax(graph_embeddings):.4f}, mean={np.nanmean(graph_embeddings):.4f}")
            if n_samples < n_components:
                # IncrementalPCA needs >= n_components samples; tiny subsample runs
                # can dip below this. Skip rather than crash the whole run.
                print(f"  PCA skipped: only {n_samples} embeddings (< {n_components})")
            else:
                # batch_size must be >= n_components and <= n_samples.
                batch_size = max(n_components, min(40, n_samples))
                pca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
                pca.fit(graph_embeddings)
                exp_var_ratio = pca.explained_variance_ratio_
                print(exp_var_ratio)
                pca_dict = {
                    "pca_1": exp_var_ratio[0],
                    "pca_2": exp_var_ratio[1],
                    "pca_3": exp_var_ratio[2],
                    "pca_4": exp_var_ratio[3],
                    "pca_5": exp_var_ratio[4],
                }

                # Effective dimension (participation ratio) from the full
                # covariance spectrum: (sum eig)^2 / sum(eig^2). Single scalar
                # collapse metric (higher = healthier), robust to the top-5
                # truncation above; used for eff-dim checkpoint selection.
                cov = np.cov(graph_embeddings, rowvar=False)
                eigs = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
                denom = float(np.square(eigs).sum())
                eff_dim = float(eigs.sum() ** 2 / denom) if denom > 0 else 0.0
                pca_dict["eff_dim"] = eff_dim

        if logs:
            epoch_metrics = {
                "train_loss": mean_train_loss,
                "val_loss": mean_val_loss,
                "epoch": epoch,
            }
            epoch_metrics.update(pca_dict)
            wandb.log(epoch_metrics, step=global_step)

        if mean_val_loss < best_loss:
            best_loss = mean_val_loss
            if save_model:
                save_checkpoint(
                    os.path.join(save_folder, f"{run_name}_checkpoint.pt"),
                    model,
                    optimizer,
                    epoch,
                    best_loss,
                    run_id,
                )

        # Effective-dim checkpoint: among epochs past warmup whose val_loss is
        # within effdim_loss_tol of the running best, keep the highest-eff-dim
        # one. Avoids the best-val-loss trap of selecting a collapsed late epoch.
        if (
            save_by_effdim
            and eff_dim is not None
            and epoch >= effdim_warmup
            and mean_val_loss <= best_loss * (1 + effdim_loss_tol)
            and eff_dim > best_eff_dim
        ):
            best_eff_dim = eff_dim
            if save_model:
                save_checkpoint(
                    os.path.join(save_folder, f"{run_name}_bestdim_checkpoint.pt"),
                    model,
                    optimizer,
                    epoch,
                    best_loss,
                    run_id,
                )
                print(
                    f"  [bestdim] saved @ epoch {epoch} "
                    f"(eff_dim={eff_dim:.2f}, val_loss={mean_val_loss:.4f})"
                )

        print(
            f"Epoch {epoch} | train_loss: {mean_train_loss:.4f}, "
            f"val_loss: {mean_val_loss:.4f}"
            + (f", eff_dim: {eff_dim:.2f}" if eff_dim is not None else "")
        )

        # Per-epoch "latest" checkpoint so a hard preemption (which never writes
        # a graceful kill-checkpoint) can resume from the last completed epoch
        # instead of restarting from scratch.
        if save_model:
            save_checkpoint(
                os.path.join(save_folder, f"{run_name}_latest_checkpoint.pt"),
                model, optimizer, epoch, best_loss, run_id,
            )

    return model, optimizer, best_loss


def main(args):
    killer = GracefulKiller()

    dataset_name = args.dataset
    seed = args.seed

    encoder_type = args.encoder
    decoder_type = args.decoder

    drop_edge_rate = args.drop_edge_rate
    mask_rate = args.mask_rate
    replace_rate = args.replace_rate
    node_pooler = args.node_pooling
    num_hidden = args.num_hidden
    num_layers = args.num_layers

    optim_type = args.optimizer
    max_epoch = args.max_epoch
    batch_size = args.batch_size
    num_workers = args.num_workers
    lr = args.lr
    use_scheduler = args.scheduler
    weight_decay = args.weight_decay

    train = args.train
    load_model = args.load_model
    resume_run = args.resume_run
    save_model = args.save_model
    logs = args.logging

    save_folder = args.save_folder
    os.makedirs(save_folder, exist_ok=True)

    scale_vals_path = args.scale_vals_path
    sample_data_folder = args.sample_data_folder
    sample_split_folder = args.sample_split_folder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    g = torch.Generator()
    g.manual_seed(seed)

    data_df = pd.read_csv(os.path.join(sample_data_folder, "sample_labels_rich.csv"))
    split_df = pd.read_csv(os.path.join(sample_split_folder, "sample_split.csv"))

    with open(scale_vals_path) as json_file:
        scale_vals = json.load(json_file)

    transform_list = [ToUndirected()]
    if args.normalize_input:
        transform_list.append(
            NormalizeData(
                scale_vals,
                edge_attr_skip_cols=[0],
                min_std=args.input_min_std if args.input_min_std > 0 else None,
                clip=args.input_clip if args.input_clip > 0 else None,
            )
        )
        print(
            f"--- Input normalization: json std "
            f"(min_std={args.input_min_std or 'off'}, clip={args.input_clip or 'off'}) ---"
        )
    else:
        print(
            "--- Manual input normalization DISABLED (normalize_input=False): "
            "raw node/edge features are used as encoder input AND as the SCE "
            "reconstruction target ---"
        )
    if args.use_virtual_node:
        transform_list.append(
            AddVirtualNode(
                mean_edge_distance=scale_vals["edge_attr"]["mean"][0],
            )
        )
    else:
        print("--- Virtual node DISABLED (use_virtual_node=False) ---")
    transforms = Compose(transform_list)

    print(f"--- Run with seed {seed} ---")
    set_random_seed(seed)

    train_mask, val_mask, test_mask = split_data(data_df, split_df)

    train_df = data_df[train_mask]
    val_df = data_df[val_mask]

    # Optional small-scale subsampling (seeded -> reproducible subset, stratified
    # by subtype). Applied to both splits so the val set used for PCA shrinks
    # alongside train.
    if args.subsample_n > 0 or args.subsample_frac < 1.0:
        print(
            f"--- Subsampling enabled (n={args.subsample_n}, "
            f"frac={args.subsample_frac}, stratify_col={args.stratify_col}) ---"
        )
        train_df = subsample_df(
            train_df, args.subsample_frac, args.subsample_n, seed,
            "train", args.stratify_col,
        )
        val_df = subsample_df(
            val_df, args.subsample_frac, args.subsample_n, seed,
            "val", args.stratify_col,
        )

    train_dataset = GraphDataset(train_df["graph_path"].tolist(), transform=transforms)
    val_dataset = GraphDataset(val_df["graph_path"].tolist(), transform=transforms)
    args.num_features = int(train_dataset[0].num_features)
    args.num_edge_features = int(train_dataset[0].edge_attr.size(1))

    print("------------GrapHist---------")
    print(f"Train graphs: {len(train_dataset)}")
    print(f"Val graphs: {len(val_dataset)}\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )

    print("Train loader created")

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )

    print("Val loader created")

    run_name = args.run_name
    checkpoint_name = f"{run_name}_checkpoint"

    # Auto-resume on restart (e.g. scheduler preemption). Prefer the graceful
    # kill-checkpoint; else fall back to the per-epoch latest checkpoint (covers
    # hard kills that never wrote a kill-checkpoint). Either lets a preempted job
    # continue from where it stopped instead of restarting from epoch 0.
    if os.path.isfile(os.path.join(save_folder, f"{run_name}_kill_checkpoint.pt")):
        checkpoint_name = f"{run_name}_kill_checkpoint.pt"
        load_model = True
        resume_run = True
    elif os.path.isfile(os.path.join(save_folder, f"{run_name}_latest_checkpoint.pt")):
        checkpoint_name = f"{run_name}_latest_checkpoint.pt"
        load_model = True
        resume_run = True

    model = build_model(args)
    model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    optimizer = create_optimizer(optim_type, model, lr, weight_decay)

    if use_scheduler:
        print("Use scheduler")
        scheduler = lambda epoch: (1 + np.cos((epoch) * np.pi / max_epoch)) * 0.5
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scheduler)
    else:
        scheduler = None

    if load_model:
        print("Loading model")
        model, optimizer, start_epoch, best_loss, run_id = load_checkpoint(
            os.path.join(save_folder, checkpoint_name), model, optimizer
        )
        model.to(device)
        if logs:
            if resume_run:
                wandb.init(
                    project="GrapHist",
                    config=args,
                    name=run_name,
                    id=run_id,
                    resume="allow",
                    dir=save_folder,
                )
            else:
                run_id = wandb.util.generate_id()
                args.run_id = run_id

                wandb.init(
                    project="GrapHist",
                    config=args,
                    name=run_name,
                    id=run_id,
                    dir=save_folder,
                )

    else:
        start_epoch, best_loss, run_id = 0, 1e8, None
        if logs:
            run_id = wandb.util.generate_id()
            args.run_id = run_id

            wandb.init(
                project="GrapHist",
                config=args,
                name=run_name,
                id=run_id,
                dir=save_folder,
            )

    if train:
        model, optimizer, best_loss = pretrain(
            model,
            (train_loader, val_loader),
            optimizer,
            max_epoch,
            device,
            scheduler,
            run_name,
            save_model=save_model,
            logs=logs,
            save_folder=save_folder,
            run_id=run_id,
            start_epoch=start_epoch,
            best_loss=best_loss,
            node_pooler=node_pooler,
            killer=killer,
            pca_every=args.pca_every,
            pca_max_batches=args.pca_max_batches,
            save_by_effdim=args.save_by_effdim,
            effdim_warmup=args.effdim_warmup,
            effdim_loss_tol=args.effdim_loss_tol,
        )

        if save_model:
            print("Saving model")
            save_checkpoint(
                os.path.join(save_folder, f"{run_name}_final.pt"),
                model,
                optimizer,
                max_epoch,
                best_loss,
                run_id,
            )

    if logs:
        wandb.finish()


if __name__ == "__main__":
    args = get_args()
    main(args)
