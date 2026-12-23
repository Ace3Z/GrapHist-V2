# NOT RUNNABLE AS-IS. Kept for the record only.
#
# This is the supervised-baseline trainer (ACM-bio / ACM-UNI rows of the cell-type
# table) as recovered from the pinned source snapshot of the run. It imports three
# names that exist nowhere in this repository, and nowhere in that snapshot either:
#
#     from dataset import NodeDataset            # dataset.py: not present
#     from models_v1 import ACM_GINNodeWrapper   # class: not defined anywhere
#     from utils import EarlyStopping, ...       # needs a sys.path bootstrap; see
#                                                # main_adaptergnn_with_cv_cell.py,
#                                                # which inserts the study root first
#
# So it cannot be executed from this tree without supplying those modules. It is
# retained because it documents the supervised-baseline protocol (fold handling,
# grid, metrics); treat it as a reference, not as a working entry point.

import os
import glob
import json
import argparse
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
from torch_geometric.transforms import ToUndirected

from utils import (
    EarlyStopping,
    set_random_seed,
    seed_worker,
)
from dataset import NodeDataset
from models_v1 import ACM_GINNodeWrapper


def get_fold_files(data_root, dataset_name, feature_set, fold_idx, organ):
    """Get all files for a specific fold."""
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
        csv_dir = "<SPLITS_DIR>"
        granularity = dataset_name.split("_")[1]  # "main" or "super"

        # For NuCLS, fold_idx refers to which fold's test set we want
        test_csv = os.path.join(csv_dir, f"fold_{fold_idx}_test.csv")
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
    """Get number of classes for the dataset."""
    if dataset_name == "panuke_20x" or dataset_name == "panuke_40x":
        return 5
    elif dataset_name == "NuCLS_main":
        return 7
    elif dataset_name == "NuCLS_super":
        return 4
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")


def compute_extra_metrics(y_true, y_pred, y_prob, n_classes):
    """
    y_true: (N,) int labels
    y_pred: (N,) int predictions
    y_prob: (N, C) predicted probabilities
    """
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


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["panuke_20x", "panuke_40x", "NuCLS_main", "NuCLS_super"],
    )
    parser.add_argument(
        "--feature_set",
        type=str,
        required=True,
        choices=["new", "uni"],
    )
    parser.add_argument(
        "--organ",
        type=str,
        default="all",
        choices=["all", "breast"],
        help="Filter by organ (only for PanNuke dataset)",
    )

    known_args, _ = parser.parse_known_args()
    dataset = known_args.dataset
    feature_set = known_args.feature_set
    organ = known_args.organ

    # Construct paths based on dataset
    base_path = "<DATA_ROOT>"
    parser.set_defaults(
        data_root=os.path.join(base_path, f"{dataset.split('_')[0]}/processed"),
        save_dir=os.path.join(
            base_path,
            f"<OUTPUT_ROOT>/node_supervised_cv_{feature_set}_{organ}",
        ),
    )

    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--epochs", type=int, default=250, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for training"
    )
    parser.add_argument(
        "--patience", type=int, default=15, help="Patience for early stopping"
    )
    parser.add_argument(
        "--delta", type=float, default=1e-2, help="Delta for early stopping"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--num_cv_splits",
        type=int,
        default=None,
        help="Number of CV splits (default: 2 for PanNuke, 4 for NuCLS)",
    )

    args = parser.parse_args()

    return args


def train(
    device,
    criterion,
    optimizer,
    train_loader,
    model,
    n_classes,
):
    model.train()
    train_loss = 0.0
    train_true, train_pred, train_prob = [], [], []

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        # Forward pass
        logits = model(batch)
        loss = criterion(logits, batch.labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        pred_labels = np.argmax(probs, axis=1)

        train_true.extend(batch.labels.detach().cpu().numpy())
        train_pred.extend(pred_labels)
        train_prob.extend(probs)

    train_prob = np.vstack(train_prob)
    train_true = np.array(train_true)
    train_pred = np.array(train_pred)

    mean_train_loss = train_loss / len(train_loader)
    extra = compute_extra_metrics(train_true, train_pred, train_prob, n_classes)

    return {
        "train_loss": mean_train_loss,
        "train_f1": extra["f1"],
        "train_bal_acc": extra["bal_acc"],
        "train_auc_roc": extra["auc_roc"],
        "train_auprc": extra["auprc"],
    }


def evaluate(
    device,
    criterion,
    val_loader,
    model,
    n_classes,
):
    model.eval()
    val_loss = 0.0
    val_true, val_pred, val_prob = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            # Forward pass
            logits = model(batch)
            loss = criterion(logits, batch.labels)
            val_loss += loss.item()

            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            pred_labels = np.argmax(probs, axis=1)

            val_true.extend(batch.labels.detach().cpu().numpy())
            val_pred.extend(pred_labels)
            val_prob.extend(probs)

    val_prob = np.vstack(val_prob)
    val_true = np.array(val_true)
    val_pred = np.array(val_pred)

    mean_val_loss = val_loss / len(val_loader)
    extra = compute_extra_metrics(val_true, val_pred, val_prob, n_classes)

    return {
        "val_loss": mean_val_loss,
        "val_f1": extra["f1"],
        "val_bal_acc": extra["bal_acc"],
        "val_auc_roc": extra["auc_roc"],
        "val_auprc": extra["auprc"],
    }


def main():
    args = parse_arguments()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    g = torch.Generator()
    g.manual_seed(args.seed)
    set_random_seed(args.seed)
    print("Set random seed to", args.seed)

    # Determine test fold and CV folds based on dataset
    if args.dataset == "panuke_20x" or args.dataset == "panuke_40x":
        test_fold = 3
        cv_folds = [1, 2]
        num_cv_splits = args.num_cv_splits if args.num_cv_splits else 2
    else:  # NuCLS
        test_fold = 5
        cv_folds = [1, 2, 3, 4]
        num_cv_splits = args.num_cv_splits if args.num_cv_splits else 4

    num_classes = get_num_classes(args.dataset)
    print(f"Dataset: {args.dataset}, Test fold: {test_fold}, CV folds: {cv_folds}")
    print(f"Num classes: {num_classes}, Num CV splits: {num_cv_splits}")

    # Get test set (held out)
    test_files = get_fold_files(
        args.data_root, args.dataset, args.feature_set, test_fold, args.organ
    )
    print(f"Test set size: {len(test_files)} files")

    # Get all training files (from CV folds)
    all_train_files = []
    for fold in cv_folds:
        fold_files = get_fold_files(
            args.data_root, args.dataset, args.feature_set, fold, args.organ
        )
        all_train_files.extend(fold_files)
    all_train_files = sorted(all_train_files)
    print(f"Total training files for CV: {len(all_train_files)}")

    transforms = ToUndirected()

    # Build test loader
    test_dataset = NodeDataset(test_files, transform=transforms)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=g,
    )

    # Get input dimension
    input_dim = test_dataset[0].x.shape[1]
    print(f"Input Dim: {input_dim}")

    # Hyperparameter search grid (similar to MIL script)
    gnn_hidden_dim_list = [256, 512]
    num_layers_list = [3, 5]
    mlp_hidden_dim_list = [64, 128]

    results_dir = os.path.join(args.save_dir, args.dataset)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "test_metrics.json")

    best_val_f1 = -float("inf")
    best_config = None
    best_models = []
    saved_model_paths = []

    # K-Fold CV for hyperparameter search
    kf = KFold(n_splits=num_cv_splits, shuffle=True, random_state=args.seed)
    all_train_files_arr = np.array(all_train_files)

    for gnn_hidden_dim in gnn_hidden_dim_list:
        for num_layers in num_layers_list:
            for mlp_hidden_dim in mlp_hidden_dim_list:
                print(
                    f"\n{'='*60}\n"
                    f"Tuning config: gnn_hidden_dim={gnn_hidden_dim}, "
                    f"num_layers={num_layers}, mlp_hidden_dim={mlp_hidden_dim}\n"
                    f"{'='*60}"
                )

                fold_val_f1_list = []
                fold_models = []

                for cv_fold, (train_idx, val_idx) in enumerate(
                    kf.split(all_train_files_arr)
                ):
                    print(f"\n  --- CV Fold {cv_fold + 1}/{num_cv_splits} ---")

                    train_files_fold = all_train_files_arr[train_idx].tolist()
                    val_files_fold = all_train_files_arr[val_idx].tolist()

                    print(
                        f"  Train: {len(train_files_fold)}, Val: {len(val_files_fold)}"
                    )

                    train_dataset = NodeDataset(train_files_fold, transform=transforms)
                    val_dataset = NodeDataset(val_files_fold, transform=transforms)

                    train_loader = DataLoader(
                        train_dataset,
                        batch_size=args.batch_size,
                        shuffle=True,
                        worker_init_fn=seed_worker,
                        generator=g,
                    )
                    val_loader = DataLoader(
                        val_dataset,
                        batch_size=args.batch_size,
                        shuffle=False,
                        worker_init_fn=seed_worker,
                        generator=g,
                    )

                    model = ACM_GINNodeWrapper(
                        in_dim=input_dim,
                        hidden_dim=gnn_hidden_dim,
                        out_dim=num_classes,
                        num_layers=num_layers,
                        mlp_hidden_dim=mlp_hidden_dim,
                        activation=args.activation,
                    ).to(device)

                    criterion = nn.CrossEntropyLoss(reduction="mean")
                    optimizer = optim.Adam(model.parameters(), lr=args.lr)
                    scheduler = optim.lr_scheduler.StepLR(
                        optimizer, step_size=max(1, args.epochs // 10), gamma=0.5
                    )
                    early_stopping = EarlyStopping(
                        patience=args.patience, delta=args.delta
                    )

                    for epoch in tqdm(range(args.epochs), desc=f"CV Fold {cv_fold+1}"):
                        train_log_dict = train(
                            device=device,
                            criterion=criterion,
                            optimizer=optimizer,
                            train_loader=train_loader,
                            model=model,
                            n_classes=num_classes,
                        )
                        val_log_dict = evaluate(
                            device=device,
                            criterion=criterion,
                            val_loader=val_loader,
                            model=model,
                            n_classes=num_classes,
                        )

                        scheduler.step()

                        # Print train and val loss
                        print(
                            f"  Epoch {epoch} | Train Loss: {train_log_dict['train_loss']:.4f} | Val Loss: {val_log_dict['val_loss']:.4f}"
                        )

                        # Early stopping based on validation loss
                        early_stopping(val_log_dict["val_loss"], model)
                        if early_stopping.early_stop:
                            print(f"  Early stopping triggered at epoch {epoch}")
                            break

                    # Load best model and evaluate
                    early_stopping.load_best_model(model)
                    best_val_log = evaluate(
                        device=device,
                        criterion=criterion,
                        val_loader=val_loader,
                        model=model,
                        n_classes=num_classes,
                    )
                    fold_val_f1_list.append(best_val_log["val_f1"])
                    fold_models.append(model)
                    print(f"  Best Val F1: {best_val_log['val_f1']:.4f}")

                mean_val_f1 = np.mean(fold_val_f1_list)
                std_val_f1 = np.std(fold_val_f1_list)
                print(f"\nConfig mean Val F1: {mean_val_f1:.4f} ± {std_val_f1:.4f}")

                if mean_val_f1 > best_val_f1:
                    best_val_f1 = mean_val_f1
                    best_config = {
                        "gnn_hidden_dim": gnn_hidden_dim,
                        "num_layers": num_layers,
                        "mlp_hidden_dim": mlp_hidden_dim,
                        "mean_val_f1": mean_val_f1,
                        "std_val_f1": std_val_f1,
                    }
                    best_models = fold_models.copy()
                    # Save best models
                    saved_model_paths = []
                    for fold_idx, fold_model in enumerate(fold_models):
                        model_path = os.path.join(
                            results_dir, f"best_model_fold{fold_idx + 1}.pt"
                        )
                        torch.save(fold_model.state_dict(), model_path)
                        saved_model_paths.append(model_path)
                    print(f"  *** New best config! Saved models. ***")

    print(f"\n{'='*60}")
    print(f"Best config: {best_config}")
    print(f"{'='*60}")

    # Evaluate best models on test set
    if not best_models:
        raise RuntimeError("No best models found during hyperparameter search.")

    test_metrics = {
        "test_loss": [],
        "test_f1": [],
        "test_bal_acc": [],
        "test_auc_roc": [],
        "test_auprc": [],
    }

    criterion = nn.CrossEntropyLoss(reduction="mean")

    for fold_idx, model in enumerate(best_models):
        test_log_dict = evaluate(
            device=device,
            criterion=criterion,
            val_loader=test_loader,
            model=model,
            n_classes=num_classes,
        )

        test_metrics["test_loss"].append(test_log_dict["val_loss"])
        test_metrics["test_f1"].append(test_log_dict["val_f1"])
        test_metrics["test_bal_acc"].append(test_log_dict["val_bal_acc"])
        test_metrics["test_auc_roc"].append(test_log_dict["val_auc_roc"])
        test_metrics["test_auprc"].append(test_log_dict["val_auprc"])

    # Compute mean and std
    mean_metrics = {}
    std_metrics = {}
    for k in test_metrics:
        mean_metrics[k] = float(np.mean(test_metrics[k]))
        std_metrics[k] = float(np.std(test_metrics[k]))

    print("-" * 30)
    print("Test Results:")
    for k in test_metrics:
        print(f"{k}: {mean_metrics[k]:.4f} ± {std_metrics[k]:.4f}")
    print("-" * 30)

    final_output = {
        "test_metrics": {
            k: {"mean": mean_metrics[k], "std": std_metrics[k]} for k in test_metrics
        },
        "best_config": best_config,
        "saved_model_paths": saved_model_paths,
    }

    with open(results_path, "w") as f:
        json.dump(final_output, f, indent=4)

    print(f"Test metrics saved to {results_path}")


if __name__ == "__main__":
    main()
