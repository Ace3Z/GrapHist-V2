import os
import time
import h5py
import json
import torch
import datetime
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from collections import Counter, defaultdict
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected
from torch_geometric.nn import global_mean_pool

from models import build_model
from utils import (
    seed_worker,
    set_random_seed,
    split_data,
    load_checkpoint,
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


def get_args_parser():

    parser = argparse.ArgumentParser("GrapHist embedding generation", add_help=False)

    # Dataset and seed
    parser.add_argument("--dataset", type=str, default="BACH")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scale",
        type=str,
        choices=["slide", "patch", "cell"],
        required=True,
        help="Scale of embeddings: slide (pooled), patch (patch-level pooled), or cell (node-level)",
    )

    # Paths
    parser.add_argument("--checkpoint_path", type=str, required=True,
                        help="Full path to pretrained model checkpoint (.pt)")
    parser.add_argument("--scale_vals_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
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
    # Overwritten from the data before the model is built; the shipped graphs are 75-dim.
    parser.add_argument("--num_edge_features", type=int, default=75)
    parser.add_argument("--batchnorm", type=str2bool, default=False)
    # Must match the pretrained checkpoint's encoder norm, else state_dict
    # loading fails (GraphNorm/LayerNorm add parameters to the encoder).
    parser.add_argument(
        "--encoder_norm",
        type=str,
        default="none",
        choices=["none", "layer", "graph"],
    )
    parser.add_argument("--encoder_layernorm", type=str2bool, default=False)
    parser.add_argument(
        "--input_norm",
        type=str,
        default="none",
        choices=["none", "batch", "layer"],
    )
    parser.add_argument("--normalize_input", type=str2bool, default=True)
    parser.add_argument("--input_min_std", type=float, default=0.0)
    parser.add_argument("--input_clip", type=float, default=0.0)
    parser.add_argument("--edge_distance_in_proj", type=str2bool, default=True)
    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--loss_fn", type=str, default="sce")
    parser.add_argument("--alpha_l", type=float, default=3)
    parser.add_argument("--concat_hidden", type=str2bool, default=True)

    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)

    # Diagnostics: if > 0, probe per-layer activation norms on this many
    # batches and exit WITHOUT generating embeddings. Use to locate which
    # layer the encoder's activation magnitude explodes at.
    parser.add_argument("--probe_layers", type=int, default=0)

    # Efficiency profiling (paper Table 4): if True, measure inference peak GPU
    # memory (GB) and mean ms/patch over profile_max_batches, then exit WITHOUT
    # writing embeddings. Run with --batch_size 1 for true per-patch metrics
    # (matches the paper's per-patch semantics). Use a fixed dataset (e.g. BACH)
    # on the same GPU as the reference (A100) for a comparable number.
    parser.add_argument("--profile_inference", type=str2bool, default=False)
    parser.add_argument("--profile_max_batches", type=int, default=2000)
    parser.add_argument("--profile_warmup", type=int, default=5)
    # Comma-separated batch sizes to sweep. Default 48 matches the paper's
    # Table 4 setup (inference on BACH, batch size 48, H200 GPU). Pass e.g.
    # "1,48,256" to also see per-patch latency vs amortized throughput.
    parser.add_argument("--profile_batch_sizes", type=str, default="48")

    return parser


def _norm_stats(t):
    """(mean, median, p99, max) of the per-row L2 norm of a [N, d] tensor."""
    if t.numel() == 0:
        return (0.0, 0.0, 0.0, 0.0)
    norms = t.detach().float().norm(dim=1)
    return (
        norms.mean().item(),
        norms.median().item(),
        torch.quantile(norms, 0.99).item(),
        norms.max().item(),
    )


def probe_encoder_layers(model, data_loader, device, n_batches=3):
    """Print per-layer activation-norm stats to locate magnitude blow-up.

    Runs a few batches through the encoder with ``return_hidden=True`` and
    reports the per-node L2-norm distribution of: the (normalised) input,
    each GNN layer's node state, the concatenated hidden (encoder output),
    the post ``encoder_to_decoder`` representation (what MIL actually sees),
    and the per-graph mean-pooled embedding.
    """
    model.eval()

    def line(tag, t):
        m, md, p99, mx = _norm_stats(t)
        print(f"    {tag:<26} mean={m:>12.3g}  median={md:>12.3g}  "
              f"p99={p99:>12.3g}  max={mx:>12.3g}")

    with torch.no_grad():
        for bi, batch in enumerate(data_loader):
            if bi >= n_batches:
                break
            batch = batch.to(device)
            x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr

            print(f"\n=== batch {bi} | nodes={x.size(0)} edges={edge_index.size(1)} ===")
            # Raw edge weight (col 0 = un-normalised spatial distance) and the
            # projected static edge features — both feed message magnitude.
            ew = edge_attr[:, 0]
            print(f"    edge_weight(col0)        min={ew.min().item():.3g}  "
                  f"median={ew.median().item():.3g}  max={ew.max().item():.3g}")
            try:
                ef = model.encoder.edge_input_proj(edge_attr)
                line("edge_feat (proj)", ef)
            except Exception:
                pass

            line("input x (normalised)", x)
            enc_rep, all_hidden = model.encoder(
                x, edge_index, edge_attr, return_hidden=True
            )
            for i, h in enumerate(all_hidden):
                line(f"after GNN layer {i}", h)

            cat = torch.cat(all_hidden, dim=1) if model._concat_hidden else enc_rep
            line("concat_hidden (enc out)", cat)
            rep = model.encoder_to_decoder(cat)
            line("encoder_to_decoder (MIL)", rep)
            pooled = global_mean_pool(rep, batch.batch)
            line("global_mean_pool (slide)", pooled)


def _profile_one_bs(model, data_loader, device, n_batches, warmup):
    """Time inference over one loader; return (peak_gb, ms_per_patch, n_patches).

    Times only the GPU forward (model.embed + mean-pool), synchronised, after a
    warmup. Peak memory is torch.cuda.max_memory_allocated (model params +
    per-batch activations). "patch" = one cell graph; total_ms / total_patches
    gives per-patch latency at bs=1 and amortized throughput at larger bs.
    """
    model.eval()
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    total_ms, n_patches, n_timed = 0.0, 0, 0
    with torch.no_grad():
        for bi, batch in enumerate(data_loader):
            if bi >= n_batches + warmup:
                break
            batch = batch.to(device)
            ng = int(batch.batch.max().item()) + 1
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            h = model.embed(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            h = global_mean_pool(h, batch.batch)
            if use_cuda:
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if bi >= warmup:  # skip warmup batches
                total_ms += dt_ms
                n_patches += ng
                n_timed += 1

    peak_gb = (
        torch.cuda.max_memory_allocated(device) / 1e9 if use_cuda else float("nan")
    )
    ms_per_patch = total_ms / n_patches if n_patches else float("nan")
    return peak_gb, ms_per_patch, n_patches, n_timed


def profile_inference(model, dataset, device, batch_sizes, n_batches, warmup,
                      n_params, num_workers, generator):
    """Sweep batch sizes and report the paper Table 4 inference metrics.

    bs=1 -> per-patch latency (kernel-launch-overhead bound); larger bs ->
    amortized throughput (the paper's ms/patch). Peak GPU mem grows with bs.
    """
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print("\n===== INFERENCE EFFICIENCY (paper Table 4) =====")
    print(f"  GPU             : {gpu}")
    print(f"  # Params (10^6) : {n_params / 1e6:.2f}")
    print(f"  {'batch':>6} {'patches':>9} {'peak_mem_GB':>12} {'ms/patch':>10}")
    for bs in batch_sizes:
        loader = DataLoader(
            dataset, batch_size=bs, shuffle=False, pin_memory=True,
            num_workers=num_workers, worker_init_fn=seed_worker, generator=generator,
        )
        peak_gb, mspp, npat, ntimed = _profile_one_bs(
            model, loader, device, n_batches, warmup
        )
        if ntimed == 0:
            print(f"  {bs:>6} {'--':>9} {'--':>12} {'--':>10}  (too few batches)")
        else:
            print(f"  {bs:>6} {npat:>9} {peak_gb:>12.4f} {mspp:>10.4f}")
    print("  (bs=1 = per-patch latency; larger bs = amortized throughput)")
    print("================================================\n")


def save_patient_h5(pid, embeddings_list, filenames_list, output_dir):
    arr = np.stack(embeddings_list, axis=0)  # shape = (n_tiles, hidden_dim)
    patient_path = os.path.join(output_dir, pid)
    os.makedirs(patient_path, exist_ok=True)
    h5_path = os.path.join(patient_path, "embeddings.h5")

    with h5py.File(h5_path, "w") as f:
        f.create_dataset(
            "embeddings", data=arr, maxshape=(None, arr.shape[1]), chunks=True
        )
        for idx, fname in enumerate(filenames_list):
            f.attrs[f"filename_{idx}"] = fname
        f.attrs["count"] = arr.shape[0]


def generate_embeddings_slide(
    model,
    data_loader,
    output_dir,
    device,
    patient_patch_counts: Counter,
):

    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    emb_buffer = defaultdict(list)
    name_buffer = defaultdict(list)

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Embedding batches"):
            batch = batch.to(device)
            h = model.embed(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
            )
            h = global_mean_pool(h, batch.batch)

            for i, pid in enumerate(batch.sample_id):

                patient_path = os.path.join(output_dir, pid)
                if os.path.exists(patient_path):
                    continue

                emb_buffer[pid].append(h[i].cpu().numpy())
                name_buffer[pid].append(batch.graph_path[i])

                if len(emb_buffer[pid]) == patient_patch_counts[pid]:
                    save_patient_h5(pid, emb_buffer[pid], name_buffer[pid], output_dir)
                    del emb_buffer[pid]
                    del name_buffer[pid]


def generate_embeddings_patch(
    model,
    data_loader,
    output_dir,
    device,
):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Embedding patches"):
            batch = batch.to(device)
            h = model.embed(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
            )
            h = global_mean_pool(h, batch.batch)

            # Save each patch's embedding individually
            for i, path in enumerate(batch.graph_path):
                patch_name = os.path.splitext(os.path.basename(path))[0]
                out_path = os.path.join(output_dir, f"{patch_name}.npy")
                np.save(out_path, h[i].cpu().numpy())


def generate_embeddings_cell(
    model,
    data_loader,
    output_dir,
    device,
):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Embedding cells"):
            batch = batch.to(device)
            h = model.embed(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
            )

            # Save node embeddings and node labels for this patch
            for i, path in enumerate(batch.graph_path):
                patch_name = os.path.splitext(os.path.basename(path))[0]
                out_path = os.path.join(output_dir, f"{patch_name}.npz")

                start = int(batch.ptr[i].item())
                end = int(batch.ptr[i + 1].item())
                emb_i = h[start : end - 1]  # remove the virtual node

                embedding = emb_i.detach().cpu().numpy()
                label = batch.label[start : end - 1].detach().cpu().numpy()
                np.savez(out_path, embedding=embedding, label=label)


def main():

    args = get_args_parser().parse_args()

    print("\n===== GRAPHIST EMBEDDING GENERATION =====")
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")
    print("=========================================\n")

    # Device & seeding
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    g = torch.Generator()
    g.manual_seed(args.seed)

    # Read labels & splits
    data_df = pd.read_csv(
        os.path.join(args.sample_data_folder, "sample_labels_rich.csv")
    )
    split_df = pd.read_csv(os.path.join(args.sample_split_folder, "sample_split.csv"))

    with open(args.scale_vals_path) as f:
        scale_vals = json.load(f)

    emb_transforms = [ToUndirected()]
    if args.normalize_input:
        emb_transforms.append(
            NormalizeData(
                scale_vals,
                edge_attr_skip_cols=[0],
                min_std=args.input_min_std if args.input_min_std > 0 else None,
                clip=args.input_clip if args.input_clip > 0 else None,
            )
        )
    else:
        print("--- Manual input normalization DISABLED (must match the checkpoint) ---")
    emb_transforms.append(
        AddVirtualNode(mean_edge_distance=scale_vals["edge_attr"]["mean"][0])
    )
    transforms = Compose(emb_transforms)

    print(f"--- Embedding generation with seed {args.seed} ---")
    set_random_seed(args.seed)

    # Compute train/val/test masks
    train_mask, val_mask, test_mask = split_data(data_df, split_df)

    # Paths & counts for train+val
    df_trainval = data_df[train_mask | val_mask].sort_values(by="sample_id")
    train_paths = df_trainval["graph_path"].tolist()
    train_counts = Counter(df_trainval["sample_id"].tolist())

    # Paths & counts for test
    df_test = data_df[test_mask].sort_values(by="sample_id")
    test_paths = df_test["graph_path"].tolist()
    test_counts = Counter(df_test["sample_id"].tolist())

    # Build datasets
    train_ds = GraphDataset(train_paths, transform=transforms)
    test_ds = GraphDataset(test_paths, transform=transforms)
    args.num_features = int(train_ds[0].num_features)
    args.num_edge_features = int(train_ds[0].edge_attr.size(1))

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )

    # Build & load model
    model = build_model(args).to(device)
    model = load_checkpoint(args.checkpoint_path, model, optimizer=None, just_model=True)
    model.eval()

    # Efficiency profiling (paper Table 4): measure inference peak GPU memory and
    # mean ms/patch, then exit without writing embeddings.
    if args.profile_inference:
        n_params = sum(p.numel() for p in model.parameters())
        batch_sizes = [int(x) for x in str(args.profile_batch_sizes).split(",")]
        profile_inference(
            model, train_ds, device, batch_sizes,
            n_batches=args.profile_max_batches, warmup=args.profile_warmup,
            n_params=n_params, num_workers=args.num_workers, generator=g,
        )
        return

    # Diagnostics-only path: locate where encoder activation magnitude
    # explodes, then exit before generating/overwriting embeddings.
    if args.probe_layers > 0:
        print(f"\n===== ENCODER LAYER NORM PROBE ({args.probe_layers} batches) =====")
        probe_encoder_layers(model, train_loader, device, n_batches=args.probe_layers)
        print("\nProbe complete (no embeddings written).")
        return

    # Generate & save — train and test go to separate subdirectories
    # so they can be directly used by the MIL evaluation scripts.
    start = time.time()
    train_output_dir = os.path.join(args.output_dir, "train")
    test_output_dir = os.path.join(args.output_dir, "test")
    print(f"Generating & saving embeddings…")
    print(f"  Train output: {train_output_dir}")
    print(f"  Test output:  {test_output_dir}")

    if args.scale == "slide":
        # Train embeddings
        generate_embeddings_slide(
            model,
            train_loader,
            train_output_dir,
            device,
            train_counts,
        )
        # Test embeddings
        generate_embeddings_slide(
            model,
            test_loader,
            test_output_dir,
            device,
            test_counts,
        )

    elif args.scale == "patch":
        # Train embeddings
        generate_embeddings_patch(
            model,
            train_loader,
            train_output_dir,
            device,
        )
        # Test embeddings
        generate_embeddings_patch(
            model,
            test_loader,
            test_output_dir,
            device,
        )

    elif args.scale == "cell":
        # Train embeddings
        generate_embeddings_cell(
            model,
            train_loader,
            train_output_dir,
            device,
        )
        # Test embeddings
        generate_embeddings_cell(
            model,
            test_loader,
            test_output_dir,
            device,
        )

    else:
        raise ValueError(
            f"Unknown scale: {args.scale}. Must be one of: slide, patch, cell"
        )

    elapsed = str(datetime.timedelta(seconds=int(time.time() - start)))

    print("\n===== SUMMARY =====")
    print(f"Train output dir : {train_output_dir}")
    print(f"Test output dir  : {test_output_dir}")
    print(f"Dataset          : {args.dataset}")
    print(f"Total time       : {elapsed}")
    print("===================\n")


if __name__ == "__main__":
    main()
