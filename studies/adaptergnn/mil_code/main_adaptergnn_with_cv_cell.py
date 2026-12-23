import sys
import os
import glob
import json
import copy
import argparse
import importlib.util

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected

# ---------------------------------------------------------------------------
# Locate the study root and preload models_v1/utils.py into sys.modules["utils"]
# (mirrors the pattern used by tune_cell.py and finetune_cell.py so
# that `from utils import create_activation` inside models_v1/acm_gin.py resolves
# to the backbone-internal utils, not ours.)
# ---------------------------------------------------------------------------
_STUDY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _STUDY_ROOT)

_models_dir = os.path.join(_STUDY_ROOT, "models_v1")
_spec = importlib.util.spec_from_file_location("utils", os.path.join(_models_dir, "utils.py"))
_models_utils = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("utils", _models_utils)
_spec.loader.exec_module(_models_utils)

from models_v1 import build_node_finetune_model  # noqa: E402
from models_v1.adapter import (  # noqa: E402
    setup_adapter_training,
    load_pretrained_into_adapter,
)
from finetune_cell import (  # noqa: E402
    CellGraphDataset,
    NormalizeFeatures,
    SqueezeEdgeAttr,
    AddVirtualNode,
    compute_normalization_stats,
)

# train_utils (set_random_seed / seed_worker live in src/train/utils.py, not
# models/utils.py).
_train_utils_spec = importlib.util.spec_from_file_location(
    "train_utils", os.path.join(_STUDY_ROOT, "utils.py"),
)
_train_utils = importlib.util.module_from_spec(_train_utils_spec)
_train_utils_spec.loader.exec_module(_train_utils)
set_random_seed = _train_utils.set_random_seed
seed_worker = _train_utils.seed_worker


# ---------------------------------------------------------------------------
# EarlyStopping (verbatim port from the source protocol's utils.py) so this script is
# self-contained and doesn't pull in his MIL classifier deps.
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.early_stop = False
        self.counter = 0
        self.best_model_state = None

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = copy.deepcopy(model.state_dict())
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0

    def load_best_model(self, model):
        model.load_state_dict(self.best_model_state)


# ---------------------------------------------------------------------------
# Fold file discovery (source logic; fold_dir now parameterized)
# ---------------------------------------------------------------------------
def get_fold_files(data_root, dataset_name, feature_set, fold_idx, organ, fold_dir):
    if dataset_name == "panuke_20x" or dataset_name == "panuke_40x":
        magnification = "20" if dataset_name == "panuke_20x" else "40"
        files = glob.glob(
            os.path.join(
                data_root,
                f"fold_{fold_idx}",
                f"images_{feature_set}_graph_dataset_{magnification}x",
                "*.pt",
            )
        )
        if organ == "breast":
            files = [f for f in files if "Breast" in os.path.basename(f)]
        return sorted(files)

    elif dataset_name == "NuCLS_main" or dataset_name == "NuCLS_super":
        granularity = dataset_name.split("_")[1]  # "main" or "super"
        test_csv = os.path.join(fold_dir, f"fold_{fold_idx}_test.csv")
        test_slides = set(pd.read_csv(test_csv)["slide_name"].tolist())

        all_files = glob.glob(
            os.path.join(
                data_root, f"rgb_{feature_set}_graph_dataset_{granularity}", "*.pt"
            )
        )
        files = []
        for fp in all_files:
            fname = os.path.basename(fp)
            slide_id = fname.split("_")[0]
            if slide_id in test_slides:
                files.append(fp)
        return sorted(files)

    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")


def get_num_classes(dataset_name):
    if dataset_name == "panuke_20x" or dataset_name == "panuke_40x":
        return 5
    elif dataset_name == "NuCLS_main":
        return 7
    elif dataset_name == "NuCLS_super":
        return 4
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")


# ---------------------------------------------------------------------------
# Metric block (verbatim from the source protocol)
# ---------------------------------------------------------------------------
def compute_extra_metrics(y_true, y_pred, y_prob, n_classes):
    metrics = {}
    metrics["f1"] = f1_score(y_true=y_true, y_pred=y_pred, average="macro")
    metrics["bal_acc"] = balanced_accuracy_score(y_true, y_pred)
    if n_classes == 2:
        pos_prob = y_prob[:, 1]
        metrics["auc_roc"] = roc_auc_score(y_true, pos_prob)
        metrics["auprc"] = average_precision_score(y_true, pos_prob)
    else:
        y_true_oh = label_binarize(y_true, classes=list(range(n_classes)))
        metrics["auc_roc"] = roc_auc_score(
            y_true_oh, y_prob, multi_class="ovr", average="macro"
        )
        metrics["auprc"] = average_precision_score(y_true_oh, y_prob, average="macro")
    return metrics


# ---------------------------------------------------------------------------
# Train / Evaluate (the source protocol's scaffolding, plus a label-level mask for the
# virtual node).
#
# AddVirtualNode adds the virtual node to every graph (zero features, edges
# to/from all real nodes, edge weight = TCGA-BRCA pretraining mean = 22.5)
# and appends a placeholder label of -1 for it. The virtual node remains in
# the forward pass during BOTH training and evaluation — it message-passes
# normally, exactly as during pretraining. The `valid = (labels >= 0)` mask
# below only excludes the virtual node from the cross-entropy loss and from
# the F1/bal_acc/AUC/AUPRC metrics, because it has no ground-truth class.
# ---------------------------------------------------------------------------
def train(device, criterion, optimizer, train_loader, model, n_classes):
    model.train()
    total_loss = 0.0
    total_batches = 0
    train_true, train_pred, train_prob = [], [], []

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch)
        labels = batch.labels

        valid = (labels >= 0) & (labels < n_classes)
        if valid.sum() == 0:
            continue

        loss = criterion(logits[valid], labels[valid])
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_batches += 1

        probs = torch.softmax(logits[valid], dim=-1).detach().cpu().numpy()
        pred_labels = np.argmax(probs, axis=1)
        train_true.extend(labels[valid].detach().cpu().numpy())
        train_pred.extend(pred_labels)
        train_prob.extend(probs)

    if total_batches == 0:
        print(
            "[WARN] train: expected=at_least_one_batch_with_valid_labels, "
            "got=zero valid batches (all virtual nodes or all labels out of "
            f"[0,{n_classes})), fallback=returning_nan_loss_and_zero_metrics",
            flush=True,
        )
        return {"train_loss": float("nan"), "train_f1": 0.0, "train_bal_acc": 0.0,
                "train_auc_roc": 0.0, "train_auprc": 0.0}

    train_prob = np.vstack(train_prob)
    train_true = np.array(train_true)
    train_pred = np.array(train_pred)
    mean_train_loss = total_loss / total_batches
    extra = compute_extra_metrics(train_true, train_pred, train_prob, n_classes)
    return {
        "train_loss": mean_train_loss,
        "train_f1": extra["f1"],
        "train_bal_acc": extra["bal_acc"],
        "train_auc_roc": extra["auc_roc"],
        "train_auprc": extra["auprc"],
    }


def evaluate(device, criterion, val_loader, model, n_classes):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    val_true, val_pred, val_prob = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            logits = model(batch)
            labels = batch.labels

            valid = (labels >= 0) & (labels < n_classes)
            if valid.sum() == 0:
                continue

            loss = criterion(logits[valid], labels[valid])
            total_loss += loss.item()
            total_batches += 1

            probs = torch.softmax(logits[valid], dim=-1).detach().cpu().numpy()
            pred_labels = np.argmax(probs, axis=1)
            val_true.extend(labels[valid].detach().cpu().numpy())
            val_pred.extend(pred_labels)
            val_prob.extend(probs)

    if total_batches == 0:
        print(
            "[WARN] evaluate: expected=at_least_one_batch_with_valid_labels, "
            "got=zero valid batches (all virtual nodes or all labels out of "
            f"[0,{n_classes})), fallback=returning_nan_loss_and_zero_metrics",
            flush=True,
        )
        return {"val_loss": float("nan"), "val_f1": 0.0, "val_bal_acc": 0.0,
                "val_auc_roc": 0.0, "val_auprc": 0.0}

    val_prob = np.vstack(val_prob)
    val_true = np.array(val_true)
    val_pred = np.array(val_pred)
    mean_val_loss = total_loss / total_batches
    extra = compute_extra_metrics(val_true, val_pred, val_prob, n_classes)
    return {
        "val_loss": mean_val_loss,
        "val_f1": extra["f1"],
        "val_bal_acc": extra["bal_acc"],
        "val_auc_roc": extra["auc_roc"],
        "val_auprc": extra["auprc"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["panuke_20x", "panuke_40x", "NuCLS_main", "NuCLS_super"])
    parser.add_argument("--feature_set", type=str, default="new",
                        choices=["new", "uni"])
    parser.add_argument("--organ", type=str, default="all",
                        choices=["all", "breast"])

    parser.add_argument("--data_root", type=str, required=True,
                        help="PanNuke: folder with fold_{1,2,3}/images_*. "
                             "NuCLS: folder with rgb_*_graph_dataset_{main,super}/.")
    parser.add_argument("--fold_dir", type=str, default=None,
                        help="NuCLS only: folder with fold_{i}_{train,test}.csv.")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--pretrained_checkpoint", type=str, required=True)

    # the source protocol's training defaults (all preserved)
    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="LR. Default 1e-5; AdapterGNN PEFT on a frozen "
                             "512-wide pretrained backbone needs a much "
                             "smaller LR than from-scratch ACM-GIN training.")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--delta", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_cv_splits", type=int, default=None,
                        help="Default: 2 for PanNuke, 4 for NuCLS (the source protocol's values).")
    parser.add_argument("--num_workers", type=int, default=4)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_arguments()

    if args.dataset.startswith("NuCLS") and args.fold_dir is None:
        raise ValueError("--fold_dir is required for NuCLS datasets "
                         "(CSVs defining per-fold test slides).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    g = torch.Generator()
    g.manual_seed(args.seed)
    set_random_seed(args.seed)
    print("Set random seed to", args.seed)

    # Fold setup (source protocol's values)
    if args.dataset == "panuke_20x" or args.dataset == "panuke_40x":
        test_fold = 3
        cv_folds = [1, 2]
        num_cv_splits = args.num_cv_splits if args.num_cv_splits else 2
    else:
        test_fold = 5
        cv_folds = [1, 2, 3, 4]
        num_cv_splits = args.num_cv_splits if args.num_cv_splits else 4

    num_classes = get_num_classes(args.dataset)
    print(f"Dataset: {args.dataset}, Test fold: {test_fold}, CV folds: {cv_folds}")
    print(f"Num classes: {num_classes}, Num CV splits: {num_cv_splits}")

    # Gather files
    test_files = get_fold_files(
        args.data_root, args.dataset, args.feature_set,
        test_fold, args.organ, args.fold_dir,
    )
    print(f"Test set size: {len(test_files)} files")

    all_train_files = []
    for fold in cv_folds:
        fold_files = get_fold_files(
            args.data_root, args.dataset, args.feature_set,
            fold, args.organ, args.fold_dir,
        )
        all_train_files.extend(fold_files)
    all_train_files = sorted(all_train_files)
    print(f"Total training files for CV: {len(all_train_files)}")

    # Input dim sanity (pretrained backbone has this pinned; still read for logs).
    sample_raw = torch.load(all_train_files[0], weights_only=False)
    input_dim = int(sample_raw.x.shape[1])
    print(f"Input dim from sample: {input_dim}")

    # Hyperparameter search grid. the source protocol's original grid is:
    #   gnn_hidden_dim_list = [256, 512]   # GIN backbone hidden dim
    #   num_layers_list     = [3, 5]       # GIN backbone depth
    #   mlp_hidden_dim_list = [64, 128]    # classifier-head hidden dim
    # For AdapterGNN v2, gnn_hidden_dim and num_layers are hard-pinned by
    # graphist.pt (hidden=512, layers=5) — loading the checkpoint into any
    # other size raises shape-mismatch errors (6 of the source protocol's 8 grid points
    # physically cannot load, verified empirically). mlp_hidden_dim is the
    # classifier head and IS free (not pretrained), so we honor the source protocol's
    # values verbatim. The remaining two grid axes use the adapter-native
    # knobs that do exist (bottleneck_dim and dropout), preserving
    # the source protocol's 2x2x2 = 8-config budget.
    mlp_hidden_dim_list = [64, 128]   # verbatim from the source protocol
    bottleneck_dim_list = [16, 64]    # AdapterGNN bottleneck width (new axis)
    dropout_list        = [0.3, 0.5]  # classifier-MLP dropout (new axis; the source protocol's
                                    # ACM_GINNodeWrapper hardcodes dropout=0.0, no CLI flag)

    # Surface every non-default configuration choice instead of letting it
    # disappear silently in the code.
    print(
        "[WARN] grid: expected=source 2x2x2 grid {gnn_hidden_dim,num_layers,"
        "mlp_hidden_dim}, got=AdapterGNN v2 constraints pin gnn_hidden_dim=512 "
        "and num_layers=5 (pretrained checkpoint shapes), fallback=honor "
        "mlp_hidden_dim{64,128} literally + substitute bottleneck_dim{16,64} "
        "and dropout{0.3,0.5} for the other two axes",
        flush=True,
    )
    print(
        "[WARN] inter_layer_dropout: expected=may_be_nonzero_per_AdapterGNN, "
        "got=not in the source grid, fallback=pinned to 0.0 for all configs",
        flush=True,
    )

    results_dir = os.path.join(args.save_dir, args.dataset)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "test_metrics.json")

    best_val_f1 = -float("inf")
    best_config = None
    best_models = []
    best_fold_transforms = []
    saved_model_paths = []

    kf = KFold(n_splits=num_cv_splits, shuffle=True, random_state=args.seed)
    all_train_files_arr = np.array(all_train_files)

    for mlp_hidden_dim in mlp_hidden_dim_list:
        for bottleneck_dim in bottleneck_dim_list:
            for dropout in dropout_list:
                print(
                    f"\n{'='*60}\n"
                    f"Tuning config: mlp_hidden_dim={mlp_hidden_dim}, "
                    f"bottleneck_dim={bottleneck_dim}, dropout={dropout}\n"
                    f"{'='*60}"
                )

                fold_val_f1_list = []
                fold_models = []
                fold_transforms = []

                for cv_fold, (train_idx, val_idx) in enumerate(
                    kf.split(all_train_files_arr)
                ):
                    print(f"\n  --- CV Fold {cv_fold + 1}/{num_cv_splits} ---")
                    train_files_fold = all_train_files_arr[train_idx].tolist()
                    val_files_fold = all_train_files_arr[val_idx].tolist()
                    print(f"  Train: {len(train_files_fold)}, Val: {len(val_files_fold)}")

                    # Per-fold normalization stats (computed from train split only).
                    print("  Computing per-fold normalization statistics...")
                    node_mean, node_std, edge_mean, edge_std = compute_normalization_stats(
                        train_files_fold
                    )

                    transforms = Compose([
                        ToUndirected(),
                        NormalizeFeatures(node_mean, node_std, edge_mean, edge_std),
                        AddVirtualNode(),
                        SqueezeEdgeAttr(),
                    ])

                    train_dataset = CellGraphDataset(train_files_fold, transform=transforms)
                    val_dataset = CellGraphDataset(val_files_fold, transform=transforms)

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

                    # Build model (backbone dims pinned by the GrapHist checkpoint).
                    class ModelArgs:
                        pass
                    model_args = ModelArgs()
                    model_args.num_features        = input_dim
                    model_args.num_hidden          = 512
                    model_args.num_layers          = 5
                    model_args.batchnorm           = False
                    model_args.activation          = args.activation
                    model_args.concat_hidden       = True
                    model_args.num_classes         = num_classes
                    model_args.bottleneck_dim      = bottleneck_dim
                    model_args.dropout             = dropout
                    model_args.inter_layer_dropout = 0.0  # pinned off; not in the source grid

                    model = build_node_finetune_model(model_args).to(device)
                    load_pretrained_into_adapter(
                        args.pretrained_checkpoint, model, device=device,
                    )

                    # Honor the source protocol's mlp_hidden_dim literally by replacing the
                    # default classifier head (Linear(512,256)->ReLU->Dropout
                    # ->Linear(256,C)) with one at the requested hidden dim.
                    # Mirrors the source protocol's ACM_GINNodeWrapper.mlp exactly.
                    clf_in_dim = model.encoder_to_decoder.out_features
                    if cv_fold == 0:
                        print(
                            f"  clf_in_dim = {clf_in_dim} "
                            f"(encoder_to_decoder.out_features; expected 512 for "
                            f"num_hidden=512, concat_hidden=True)"
                        )
                    model.classifier = nn.Sequential(
                        nn.Linear(clf_in_dim, mlp_hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(p=dropout),
                        nn.Linear(mlp_hidden_dim, num_classes),
                    ).to(device)

                    setup_adapter_training(model)

                    if cv_fold == 0:
                        trainable = sum(
                            p.numel() for p in model.parameters() if p.requires_grad
                        )
                        total = sum(p.numel() for p in model.parameters())
                        print(
                            f"  trainable params: {trainable:,}/{total:,} "
                            f"({100*trainable/total:.1f}%)"
                        )

                    # Unweighted CE, as in the source supervised baselines
                    # (ACM-bio / ACM-UNI). Their learning rate and grid differ,
                    # and the DINOv2 / MAE / frozen-probe rows use another
                    # protocol, so no comparison here is fully matched.
                    criterion = nn.CrossEntropyLoss(reduction="mean")

                    optimizer = optim.Adam(
                        filter(lambda p: p.requires_grad, model.parameters()),
                        lr=args.lr,
                    )
                    scheduler = optim.lr_scheduler.StepLR(
                        optimizer, step_size=max(1, args.epochs // 10), gamma=0.5,
                    )
                    early_stopping = EarlyStopping(
                        patience=args.patience, delta=args.delta,
                    )

                    for epoch in tqdm(range(args.epochs), desc=f"CV Fold {cv_fold+1}"):
                        train_log_dict = train(
                            device=device, criterion=criterion, optimizer=optimizer,
                            train_loader=train_loader, model=model, n_classes=num_classes,
                        )
                        val_log_dict = evaluate(
                            device=device, criterion=criterion, val_loader=val_loader,
                            model=model, n_classes=num_classes,
                        )
                        scheduler.step()
                        print(
                            f"  Epoch {epoch} | Train Loss: {train_log_dict['train_loss']:.4f} "
                            f"| Val Loss: {val_log_dict['val_loss']:.4f}"
                        )
                        early_stopping(val_log_dict["val_loss"], model)
                        if early_stopping.early_stop:
                            print(f"  Early stopping triggered at epoch {epoch}")
                            break

                    early_stopping.load_best_model(model)
                    best_val_log = evaluate(
                        device=device, criterion=criterion, val_loader=val_loader,
                        model=model, n_classes=num_classes,
                    )
                    fold_val_f1_list.append(best_val_log["val_f1"])
                    fold_models.append(model)
                    fold_transforms.append(transforms)
                    print(f"  Best Val F1: {best_val_log['val_f1']:.4f}")

                mean_val_f1 = float(np.mean(fold_val_f1_list))
                std_val_f1 = float(np.std(fold_val_f1_list))
                print(f"\nConfig mean Val F1: {mean_val_f1:.4f} +- {std_val_f1:.4f}")

                if mean_val_f1 > best_val_f1:
                    best_val_f1 = mean_val_f1
                    best_config = {
                        "mlp_hidden_dim": mlp_hidden_dim,
                        "bottleneck_dim": bottleneck_dim,
                        "dropout": dropout,
                        "mean_val_f1": mean_val_f1,
                        "std_val_f1": std_val_f1,
                    }
                    best_models = fold_models.copy()
                    best_fold_transforms = fold_transforms.copy()
                    saved_model_paths = []
                    for fold_idx, fold_model in enumerate(fold_models):
                        model_path = os.path.join(
                            results_dir, f"best_model_fold{fold_idx + 1}.pt",
                        )
                        torch.save(fold_model.state_dict(), model_path)
                        saved_model_paths.append(model_path)
                    print("  *** New best config! Saved models. ***")

    print(f"\n{'='*60}\nBest config: {best_config}\n{'='*60}")

    if not best_models:
        raise RuntimeError("No best models found during hyperparameter search.")

    # Test eval: each fold's best model evaluated on the held-out test set,
    # using that fold's own normalization stats (correct: test never sees
    # other folds' means/stds).
    test_metrics = {
        "test_loss": [], "test_f1": [], "test_bal_acc": [],
        "test_auc_roc": [], "test_auprc": [],
    }
    criterion = nn.CrossEntropyLoss(reduction="mean")
    for fold_idx, (model, fold_transform) in enumerate(
        zip(best_models, best_fold_transforms)
    ):
        test_dataset = CellGraphDataset(test_files, transform=fold_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=args.num_workers,
            worker_init_fn=seed_worker,
            generator=g,
        )
        test_log_dict = evaluate(
            device=device, criterion=criterion, val_loader=test_loader,
            model=model, n_classes=num_classes,
        )
        test_metrics["test_loss"].append(test_log_dict["val_loss"])
        test_metrics["test_f1"].append(test_log_dict["val_f1"])
        test_metrics["test_bal_acc"].append(test_log_dict["val_bal_acc"])
        test_metrics["test_auc_roc"].append(test_log_dict["val_auc_roc"])
        test_metrics["test_auprc"].append(test_log_dict["val_auprc"])

    mean_metrics = {k: float(np.mean(v)) for k, v in test_metrics.items()}
    std_metrics = {k: float(np.std(v)) for k, v in test_metrics.items()}

    print("-" * 30)
    print("Test Results:")
    for k in test_metrics:
        print(f"{k}: {mean_metrics[k]:.4f} +- {std_metrics[k]:.4f}")
    print("-" * 30)

    final_output = {
        "test_metrics": {
            k: {"mean": mean_metrics[k], "std": std_metrics[k]} for k in test_metrics
        },
        "best_config": best_config,
        "saved_model_paths": saved_model_paths,
        "per_fold_test_metrics": test_metrics,
    }
    with open(results_path, "w") as f:
        json.dump(final_output, f, indent=4)
    print(f"Test metrics saved to {results_path}")


if __name__ == "__main__":
    main()
