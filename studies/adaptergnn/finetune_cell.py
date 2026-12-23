import sys
import os
import importlib
import importlib.util

# acm_gin.py does `from utils import create_activation` expecting models/utils.py.
# We must ensure that resolves correctly without breaking our own `from utils import ...`.
# Solution: pre-import models/utils.py into sys.modules["utils"] before anything else.
_models_dir = os.path.join(os.path.dirname(__file__), "models_v1")
_spec = importlib.util.spec_from_file_location("utils", os.path.join(_models_dir, "utils.py"))
_models_utils = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("utils", _models_utils)
_spec.loader.exec_module(_models_utils)

import json
import torch
import wandb
import argparse
import numpy as np
import pandas as pd

from collections import Counter
from sklearn.metrics import f1_score, accuracy_score, classification_report
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected, BaseTransform
from torch_geometric.data import Dataset

from models_v1 import build_node_finetune_model
from models_v1.adapter import setup_adapter_training, setup_head_only, setup_full_finetuning, load_pretrained_into_adapter
# Import from train/utils.py explicitly (not models/utils.py)
_train_utils_spec = importlib.util.spec_from_file_location(
    "train_utils", os.path.join(os.path.dirname(__file__), "utils.py")
)
_train_utils = importlib.util.module_from_spec(_train_utils_spec)
_train_utils_spec.loader.exec_module(_train_utils)
set_random_seed = _train_utils.set_random_seed
seed_worker = _train_utils.seed_worker
save_checkpoint = _train_utils.save_checkpoint
GracefulKiller = _train_utils.GracefulKiller


def get_args():
    parser = argparse.ArgumentParser(
        description="Cell-level AdapterGNN fine-tuning for GraphHist"
    )

    # Dataset
    parser.add_argument("--dataset", type=str, default="NuCLS")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for training (random init, dropout, shuffling)")
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Seed for the val-slice carve-out from the predefined "
                             "train fold (keep fixed across runs for apples-to-apples "
                             "comparison).")

    # Paths
    parser.add_argument("--data_folder", type=str, required=True,
                        help="Folder containing .pt graph files and sample_labels_rich.csv")
    parser.add_argument("--save_folder", type=str, required=True)
    parser.add_argument("--pretrained_checkpoint", type=str, required=True)
    parser.add_argument("--split_file", type=str, default=None,
                        help="CSV with columns [sample_id, split]. If not provided, "
                             "creates a patient-level 70/15/15 split.")
    parser.add_argument("--fold_dir", type=str, default=None,
                        help="Directory containing fold_X_train.csv / fold_X_test.csv")
    parser.add_argument("--fold", type=int, default=None,
                        help="Which fold to use (1-5 for NuCLS, 1-3 for PanNuke).")

    # PanNuke-specific
    parser.add_argument("--pannuke_mode", action="store_true",
                        help="Use PanNuke folder-based folds instead of NuCLS CSV folds. "
                             "--data_folder should be the path to panuke/processed/.")
    parser.add_argument("--pannuke_magnification", type=str, default="40x",
                        choices=["20x", "40x"],
                        help="PanNuke magnification (only used with --pannuke_mode).")
    parser.add_argument("--tissue_filter", type=str, default=None,
                        help="If set (e.g. 'Breast'), keep only .pt files whose "
                             "basename starts with <tissue_filter>_. Applied to "
                             "train/val/test. Used for the paper's breast-only subset.")

    # Model parameters (must match pre-trained model)
    parser.add_argument("--num_hidden", type=int, required=True)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--batchnorm", action="store_true")
    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--concat_hidden", action="store_true")

    # Adapter parameters
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--bottleneck_dim", type=int, default=16)
    parser.add_argument("--inter_layer_dropout", type=float, default=0.0,
                        help="Dropout between GNN layers, applied after adapter "
                             "residuals on every layer (matching AdapterGNN). "
                             "0.0 = off.")
    parser.add_argument("--full_finetune", action="store_true",
                        help="Unfreeze all parameters (full fine-tuning baseline).")
    parser.add_argument("--head_only", action="store_true",
                        help="Freeze everything except encoder_to_decoder + classifier "
                             "(diagnostic baseline, no adapters trained).")
    parser.add_argument("--no_pretrain", action="store_true",
                        help="Skip loading pre-trained weights (random init baseline).")

    # Training parameters
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--class_weights", action="store_true", default=True)
    parser.add_argument("--no_class_weights", action="store_true")

    parser.add_argument("--logging", action="store_true")
    parser.add_argument("--no_virtual_node", action="store_true",
                        help="Skip adding virtual node (use if pre-trained model "
                             "was trained without virtual nodes)")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dataset & Transforms
# ---------------------------------------------------------------------------

class CellGraphDataset(Dataset):
    """Loads cell graphs with per-node labels from .pt files.

    Both NuCLS (`rgb_new_graph_dataset_*`) and PanNuke
    (`images_new_graph_dataset_*`) use the same schema: 96-dim node features
    `x`, per-node `labels` (plural), `edge_attr` shape (E, 1). Verified by
    direct inspection of sample files from both datasets.
    """

    def __init__(self, graph_paths, transform=None):
        super().__init__(None, transform)
        self.graph_paths = graph_paths

    @property
    def processed_file_names(self):
        return self.graph_paths

    def len(self):
        return len(self.graph_paths)

    def get(self, idx):
        graph_path = self.graph_paths[idx]
        graph = torch.load(graph_path, weights_only=False)
        graph.graph_path = graph_path
        return graph


class NormalizeFeatures(BaseTransform):
    """Z-score normalization of node and edge features using training set stats."""

    def __init__(self, node_mean, node_std, edge_mean=None, edge_std=None):
        self.node_mean = node_mean
        self.node_std = node_std
        self.edge_mean = edge_mean
        self.edge_std = edge_std

    def forward(self, data):
        data.x = (data.x - self.node_mean) / self.node_std
        if self.edge_mean is not None and data.edge_attr is not None:
            data.edge_attr = (data.edge_attr - self.edge_mean) / self.edge_std
        return data


class SqueezeEdgeAttr(BaseTransform):
    """Squeeze edge_attr from (E, 1) to (E,) for ACM_GIN compatibility."""

    def forward(self, data):
        if data.edge_attr is not None and data.edge_attr.dim() == 2:
            data.edge_attr = data.edge_attr.squeeze(-1)
        return data


class AddVirtualNode(BaseTransform):
    """Add a virtual node connected to all real nodes.

    Uses the same fixed edge weight (22.5) as the pre-training pipeline
    to preserve the pre-trained model's configuration during fine-tuning.
    """

    VIRTUAL_EDGE_WEIGHT = 22.5  # matches src/train/utils.py (pre-training)

    def forward(self, data):
        num_nodes = data.num_nodes
        device = data.x.device

        # Virtual node with zero features
        virtual_feat = torch.zeros((1, data.x.size(-1)), device=device)
        data.x = torch.cat([data.x, virtual_feat], dim=0)

        # Bidirectional edges to/from all real nodes
        row = torch.arange(num_nodes, device=device)
        col = torch.full((num_nodes,), num_nodes, device=device)
        new_edges = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
        data.edge_index = torch.cat([data.edge_index, new_edges], dim=1)

        data.virtual_node_index = torch.tensor([num_nodes], device=device)

        # Edge attr: fixed weight matching pre-training configuration
        if data.edge_attr is not None:
            if data.edge_attr.dim() == 1:
                new_attr = torch.full(
                    (2 * num_nodes,), self.VIRTUAL_EDGE_WEIGHT, device=device
                )
            else:
                new_attr = torch.full(
                    (2 * num_nodes, data.edge_attr.size(-1)),
                    self.VIRTUAL_EDGE_WEIGHT, device=device,
                )
            data.edge_attr = torch.cat([data.edge_attr, new_attr], dim=0)

        # Virtual node label (ignored during loss computation)
        if hasattr(data, "labels"):
            data.labels = torch.cat([
                data.labels,
                torch.full((1,), -1, dtype=data.labels.dtype, device=device),
            ])

        return data


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def create_patient_split(graph_paths, seed=0, train_ratio=0.7, val_ratio=0.15):
    """Create a patient-level train/val/test split."""
    # Extract patient IDs
    path_to_patient = {}
    for p in graph_paths:
        fname = os.path.basename(p).replace(".pt", "")
        patient = fname.split("_id-")[0]
        path_to_patient[p] = patient

    patients = sorted(set(path_to_patient.values()))
    rng = np.random.RandomState(seed)
    rng.shuffle(patients)

    n_train = int(len(patients) * train_ratio)
    n_val = int(len(patients) * val_ratio)
    train_patients = set(patients[:n_train])
    val_patients = set(patients[n_train : n_train + n_val])
    test_patients = set(patients[n_train + n_val :])

    train_paths = [p for p in graph_paths if path_to_patient[p] in train_patients]
    val_paths = [p for p in graph_paths if path_to_patient[p] in val_patients]
    test_paths = [p for p in graph_paths if path_to_patient[p] in test_patients]

    print(f"Patient split: {len(train_patients)} train, {len(val_patients)} val, "
          f"{len(test_patients)} test")
    print(f"Graph split: {len(train_paths)} train, {len(val_paths)} val, "
          f"{len(test_paths)} test")

    return train_paths, val_paths, test_paths


def load_split_file(graph_paths, split_file):
    """Load train/val/test split from a CSV file."""
    split_df = pd.read_csv(split_file)
    split_map = dict(zip(split_df["sample_id"], split_df["split"]))

    train_paths, val_paths, test_paths = [], [], []
    for p in graph_paths:
        fname = os.path.basename(p).replace(".pt", "")
        split = split_map.get(fname)
        if split == "train":
            train_paths.append(p)
        elif split == "val":
            val_paths.append(p)
        elif split == "test":
            test_paths.append(p)

    return train_paths, val_paths, test_paths


def load_fold_split(graph_paths, fold_dir, fold, val_ratio=0.15, seed=42):
    """Load train/test from NuCLS fold CSVs, carve val from train patients.

    Fold CSVs have columns: slide_name, hospital, type, fold.
    Graph filenames start with slide_name (e.g. TCGA-A1-A0SP-DX1_id-...).
    """
    train_df = pd.read_csv(os.path.join(fold_dir, f"fold_{fold}_train.csv"))
    test_df = pd.read_csv(os.path.join(fold_dir, f"fold_{fold}_test.csv"))

    train_slides = set(train_df["slide_name"].tolist())
    test_slides = set(test_df["slide_name"].tolist())

    # Carve validation set from train patients
    train_list = sorted(train_slides)
    rng = np.random.RandomState(seed)
    rng.shuffle(train_list)
    n_val = max(1, int(len(train_list) * val_ratio))
    val_slides = set(train_list[:n_val])
    train_slides = train_slides - val_slides

    # Map graph paths to splits
    path_to_patient = {}
    for p in graph_paths:
        fname = os.path.basename(p).replace(".pt", "")
        path_to_patient[p] = fname.split("_id-")[0]

    train_paths = [p for p in graph_paths if path_to_patient[p] in train_slides]
    val_paths = [p for p in graph_paths if path_to_patient[p] in val_slides]
    test_paths = [p for p in graph_paths if path_to_patient[p] in test_slides]

    print(f"Fold {fold}: {len(train_slides)} train, {len(val_slides)} val, "
          f"{len(test_slides)} test patients")
    print(f"  Graphs: {len(train_paths)} train, {len(val_paths)} val, {len(test_paths)} test")

    return train_paths, val_paths, test_paths


def load_pannuke_fold(panuke_root, magnification, held_out_fold,
                      val_ratio=0.15, seed=42, tissue_filter=None):
    """Load PanNuke train/val/test paths for a given held-out fold.

    Fold layout on disk:
        {panuke_root}/fold_{1,2,3}/images_new_graph_dataset_{20x,40x}/*.pt

    held_out_fold (1/2/3) is used as test. The other two folds are concatenated
    into train+val; val is carved off by shuffling the concatenated list with
    `seed` and taking `val_ratio` of it.

    If tissue_filter is given (e.g. "Breast"), only `.pt` files whose basename
    starts with that prefix are kept. This matches the paper's
    "Breast-only subset" evaluation.
    """
    if held_out_fold not in (1, 2, 3):
        raise ValueError(f"PanNuke fold must be 1/2/3, got {held_out_fold}")
    if magnification not in ("20x", "40x"):
        raise ValueError(
            f"magnification must be '20x' or '40x', got {magnification!r}"
        )

    fold_subfolder = f"images_new_graph_dataset_{magnification}"

    def _list_fold(k):
        folder = os.path.join(panuke_root, f"fold_{k}", fold_subfolder)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"PanNuke fold folder missing: {folder}")
        paths = sorted(
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.endswith(".pt")
        )
        if tissue_filter is not None:
            prefix = f"{tissue_filter}_"
            paths = [p for p in paths if os.path.basename(p).startswith(prefix)]
        return paths

    test_paths = _list_fold(held_out_fold)
    other_paths = []
    for k in (1, 2, 3):
        if k == held_out_fold:
            continue
        other_paths.extend(_list_fold(k))

    rng = np.random.RandomState(seed)
    idx = np.arange(len(other_paths))
    rng.shuffle(idx)
    n_val = max(1, int(len(other_paths) * val_ratio))
    val_idx = set(idx[:n_val].tolist())
    train_paths = [p for i, p in enumerate(other_paths) if i not in val_idx]
    val_paths = [p for i, p in enumerate(other_paths) if i in val_idx]

    print(f"PanNuke fold {held_out_fold} (test) @ {magnification}"
          + (f", tissue={tissue_filter}" if tissue_filter else "")
          + f": {len(train_paths)} train, {len(val_paths)} val, {len(test_paths)} test")

    return train_paths, val_paths, test_paths


# ---------------------------------------------------------------------------
# Normalization stats
# ---------------------------------------------------------------------------

def compute_normalization_stats(graph_paths):
    """Compute mean/std of node and edge features from a set of graphs."""
    all_x, all_edge = [], []
    for p in graph_paths:
        g = torch.load(p, weights_only=False)
        all_x.append(g.x)
        if g.edge_attr is not None:
            all_edge.append(g.edge_attr)

    all_x = torch.cat(all_x, dim=0)
    node_mean = all_x.mean(dim=0)
    node_std = all_x.std(dim=0).clamp(min=1e-6)

    edge_mean, edge_std = None, None
    if all_edge:
        all_edge = torch.cat(all_edge, dim=0)
        edge_mean = all_edge.mean(dim=0)
        edge_std = all_edge.std(dim=0).clamp(min=1e-6)

    return node_mean, node_std, edge_mean, edge_std


# ---------------------------------------------------------------------------
# Training / Evaluation
# ---------------------------------------------------------------------------

def compute_class_weights(graph_paths, num_classes, device):
    """Compute inverse-frequency class weights from node labels."""
    counts = torch.zeros(num_classes)
    for p in graph_paths:
        g = torch.load(p, weights_only=False)
        for label in g.labels.tolist():
            if 0 <= label < num_classes:
                counts[label] += 1
    total = counts.sum()
    weights = total / (num_classes * counts.clamp(min=1))
    return weights.to(device)


def train_one_epoch(model, loader, optimizer, criterion, device, num_classes):
    model.train()
    total_loss = 0.0
    total_nodes = 0
    all_preds, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)  # (total_nodes, num_classes)
        labels = batch.labels  # (total_nodes,)

        # Mask out virtual nodes (label == -1) and invalid labels
        valid = (labels >= 0) & (labels < num_classes)
        if valid.sum() == 0:
            continue

        loss = criterion(logits[valid], labels[valid])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        n = valid.sum().item()
        total_loss += loss.item() * n
        total_nodes += n
        all_preds.extend(logits[valid].argmax(dim=1).cpu().tolist())
        all_labels.extend(labels[valid].cpu().tolist())

    return {
        "loss": total_loss / max(total_nodes, 1),
        "f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "acc": accuracy_score(all_labels, all_preds),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total_nodes = 0
    all_preds, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        labels = batch.labels

        valid = (labels >= 0) & (labels < num_classes)
        if valid.sum() == 0:
            continue

        loss = criterion(logits[valid], labels[valid])
        n = valid.sum().item()
        total_loss += loss.item() * n
        total_nodes += n
        all_preds.extend(logits[valid].argmax(dim=1).cpu().tolist())
        all_labels.extend(labels[valid].cpu().tolist())

    return {
        "loss": total_loss / max(total_nodes, 1),
        "f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "acc": accuracy_score(all_labels, all_preds),
        "preds": all_preds,
        "labels": all_labels,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    killer = GracefulKiller()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    g = torch.Generator()
    g.manual_seed(args.seed)
    set_random_seed(args.seed)

    save_folder = args.save_folder
    os.makedirs(save_folder, exist_ok=True)

    # ---- Discover graph files & split ----
    if args.pannuke_mode:
        if args.fold is None:
            raise ValueError("--pannuke_mode requires --fold (1/2/3)")
        train_paths, val_paths, test_paths = load_pannuke_fold(
            panuke_root=args.data_folder,
            magnification=args.pannuke_magnification,
            held_out_fold=args.fold,
            seed=args.split_seed,
            tissue_filter=args.tissue_filter,
        )
        all_pt_files = train_paths + val_paths + test_paths
    else:
        data_folder = args.data_folder
        all_pt_files = sorted([
            os.path.join(data_folder, f)
            for f in os.listdir(data_folder) if f.endswith(".pt")
        ])
        print(f"Found {len(all_pt_files)} graph files")

        if args.fold_dir and args.fold:
            train_paths, val_paths, test_paths = load_fold_split(
                all_pt_files, args.fold_dir, args.fold, seed=args.split_seed
            )
        elif args.split_file:
            train_paths, val_paths, test_paths = load_split_file(
                all_pt_files, args.split_file,
            )
        else:
            train_paths, val_paths, test_paths = create_patient_split(
                all_pt_files, seed=args.split_seed
            )

    # ---- Compute normalization stats from training set ----
    print("Computing normalization statistics from training set...")
    node_mean, node_std, edge_mean, edge_std = compute_normalization_stats(train_paths)
    print(f"  Node features: {node_mean.shape[0]} dims")

    # Save normalization stats
    stats = {
        "node_mean": node_mean.tolist(),
        "node_std": node_std.tolist(),
    }
    if edge_mean is not None:
        stats["edge_mean"] = edge_mean.tolist()
        stats["edge_std"] = edge_std.tolist()
    with open(os.path.join(save_folder, "normalization_stats.json"), "w") as f:
        json.dump(stats, f)

    # ---- Transforms ----
    transform_list = [
        ToUndirected(),
        NormalizeFeatures(node_mean, node_std, edge_mean, edge_std),
    ]
    if not args.no_virtual_node:
        transform_list.append(AddVirtualNode())
    transform_list.append(SqueezeEdgeAttr())
    transforms = Compose(transform_list)

    # ---- Datasets ----
    train_dataset = CellGraphDataset(train_paths, transform=transforms)
    val_dataset = CellGraphDataset(val_paths, transform=transforms)
    test_dataset = CellGraphDataset(test_paths, transform=transforms)

    sample_raw = torch.load(train_paths[0], weights_only=False)
    args.num_features = int(sample_raw.x.shape[1])

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    print(f"Node features: {args.num_features}, Classes: {args.num_classes}")

    # ---- Label statistics ----
    label_counts = Counter()
    for p in train_paths:
        g_data = torch.load(p, weights_only=False)
        label_counts.update(g_data.labels.tolist())
    print(f"Training label distribution: {dict(sorted(label_counts.items()))}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )

    # ---- Model ----
    model = build_node_finetune_model(args).to(device)

    # Load pre-trained weights
    if args.no_pretrain:
        print("\nSkipping pre-trained weights (random init baseline)")
    else:
        missing, unexpected = load_pretrained_into_adapter(
            args.pretrained_checkpoint, model, device=device
        )
        print(f"\nLoaded pre-trained checkpoint: {args.pretrained_checkpoint}")
        print(f"  Missing keys (expected — adapter/classifier): {len(missing)}")
        if unexpected:
            print(f"  WARNING — unexpected keys: {unexpected}")

    # Freeze/unfreeze
    if args.head_only:
        setup_head_only(model)
        print("Mode: HEAD-ONLY (frozen backbone + projection + classifier)")
    elif args.full_finetune:
        setup_full_finetuning(model)
        print("Mode: FULL fine-tuning (all parameters trainable)")
    else:
        setup_adapter_training(model)
        print(
            f"Mode: PEFT AdapterGNN 2-branch (alpha-guided, "
            f"bottleneck={args.bottleneck_dim}, "
            f"inter_layer_dropout={args.inter_layer_dropout})"
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")

    # ---- Optimizer & Loss ----
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = None
    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: (1 + np.cos(epoch * np.pi / args.max_epoch)) * 0.5,
        )

    if args.class_weights and not args.no_class_weights:
        weights = compute_class_weights(train_paths, args.num_classes, device)
        print(f"Class weights: {weights.cpu().tolist()}")
    else:
        weights = None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    # ---- Wandb ----
    if args.logging:
        wandb.init(
            project="GrapHist-finetune-cell",
            config=vars(args),
            name=f"{args.dataset}_cell_adapter_bn{args.bottleneck_dim}_seed{args.seed}",
        )

    # ---- Training loop ----
    best_val_f1 = 0.0
    patience_counter = 0
    best_epoch = 0
    history = []  # per-epoch metrics for overfitting diagnostics

    print(f"\n--- Cell-level fine-tuning with seed {args.seed} ---")

    for epoch in range(args.max_epoch):
        if killer.kill_now:
            print("Graceful termination requested. Saving checkpoint...")
            save_checkpoint(
                os.path.join(save_folder, "kill_checkpoint.pt"),
                model, optimizer, epoch, best_val_f1, None,
            )
            break

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.num_classes
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device, args.num_classes
        )

        if scheduler is not None:
            scheduler.step()

        log_str = (
            f"Epoch {epoch+1:03d} | "
            f"Train loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1']:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f}, F1: {val_metrics['f1']:.4f}, "
            f"Acc: {val_metrics['acc']:.4f}"
        )
        print(log_str)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_f1": train_metrics["f1"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_f1": val_metrics["f1"],
            "val_acc": val_metrics["acc"],
            "lr": optimizer.param_groups[0]["lr"],
        })

        if args.logging:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_f1": train_metrics["f1"],
                "train_acc": train_metrics["acc"],
                "val_loss": val_metrics["loss"],
                "val_f1": val_metrics["f1"],
                "val_acc": val_metrics["acc"],
                "lr": optimizer.param_groups[0]["lr"],
            })

        # Early stopping on val F1
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch + 1
            patience_counter = 0
            save_checkpoint(
                os.path.join(save_folder, "best_adapter_model.pt"),
                model, optimizer, epoch, best_val_f1, None,
            )
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch+1} (patience={args.patience})")
                break

    print(f"\nBest val F1: {best_val_f1:.4f} at epoch {best_epoch}")

    # ---- Test evaluation ----
    best_ckpt = torch.load(
        os.path.join(save_folder, "best_adapter_model.pt"), weights_only=False
    )
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_metrics = evaluate(model, test_loader, criterion, device, args.num_classes)
    print(f"\nTest loss: {test_metrics['loss']:.4f}")
    print(f"Test F1 (macro): {test_metrics['f1']:.4f}")
    print(f"Test Accuracy: {test_metrics['acc']:.4f}")
    print("\nClassification Report:")
    print(classification_report(
        test_metrics["labels"], test_metrics["preds"], zero_division=0,
    ))

    if args.logging:
        wandb.log({
            "test_loss": test_metrics["loss"],
            "test_f1": test_metrics["f1"],
            "test_acc": test_metrics["acc"],
        })
        wandb.finish()

    # Save results
    results = {
        "test_loss": test_metrics["loss"],
        "test_f1": test_metrics["f1"],
        "test_acc": test_metrics["acc"],
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "args": vars(args),
    }
    with open(os.path.join(save_folder, "finetune_cell_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save per-epoch training history for overfitting diagnostics
    with open(os.path.join(save_folder, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nResults saved to {save_folder}")


if __name__ == "__main__":
    args = get_args()
    main(args)
