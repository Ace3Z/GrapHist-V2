import sys
import os
import importlib
import importlib.util

# Resolve models/utils.py before anything else
_models_dir = os.path.join(os.path.dirname(__file__), "models_v1")
_spec = importlib.util.spec_from_file_location("utils", os.path.join(_models_dir, "utils.py"))
_models_utils = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("utils", _models_utils)
_spec.loader.exec_module(_models_utils)

import json
import torch
import argparse
import numpy as np
import optuna

from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected

from models_v1 import build_node_finetune_model
from models_v1.adapter import setup_adapter_training, load_pretrained_into_adapter

# Import from train/utils.py
_train_utils_spec = importlib.util.spec_from_file_location(
    "train_utils", os.path.join(os.path.dirname(__file__), "utils.py")
)
_train_utils = importlib.util.module_from_spec(_train_utils_spec)
_train_utils_spec.loader.exec_module(_train_utils)
set_random_seed = _train_utils.set_random_seed
seed_worker = _train_utils.seed_worker
GracefulKiller = _train_utils.GracefulKiller

# Reuse transforms and data loading from finetune_cell
from finetune_cell import (
    CellGraphDataset,
    NormalizeFeatures,
    SqueezeEdgeAttr,
    AddVirtualNode,
    load_fold_split,
    load_pannuke_fold,
    compute_normalization_stats,
    compute_class_weights,
    train_one_epoch,
    evaluate,
)


def get_args():
    parser = argparse.ArgumentParser(description="Optuna HP tuning for AdapterGNN")
    parser.add_argument("--pretrained_checkpoint", type=str, required=True)
    parser.add_argument("--data_folder", type=str, required=True,
                        help="NuCLS: folder with all .pt files. "
                             "PanNuke: path to panuke/processed/ (parent of fold_{1,2,3}/).")
    parser.add_argument("--fold_dir", type=str, default=None,
                        help="NuCLS only: dir with fold_X_train.csv / fold_X_test.csv.")
    parser.add_argument("--save_folder", type=str, required=True)
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=4)

    # PanNuke-specific
    parser.add_argument("--pannuke_mode", action="store_true",
                        help="Use PanNuke folder-based 3-fold CV instead of NuCLS 5-fold.")
    parser.add_argument("--pannuke_magnification", type=str, default="40x",
                        choices=["20x", "40x"])
    parser.add_argument("--tissue_filter", type=str, default=None,
                        help="Keep only .pt files whose basename starts with "
                             "<tissue_filter>_ (e.g. 'Breast' for the breast-only subset).")
    return parser.parse_args()


def run_one_fold(train_paths, val_paths, bottleneck_dim, lr, dropout,
                inter_layer_dropout, batch_size, patience,
                node_mean, node_std, edge_mean, edge_std,
                class_weights, num_features, num_classes,
                pretrained_checkpoint, seed, num_workers, device):
    """Train on one fold, return best val macro-F1."""

    set_random_seed(seed)

    transforms = Compose([
        ToUndirected(),
        NormalizeFeatures(node_mean, node_std, edge_mean, edge_std),
        AddVirtualNode(),
        SqueezeEdgeAttr(),
    ])

    train_dataset = CellGraphDataset(train_paths, transform=transforms)
    val_dataset = CellGraphDataset(val_paths, transform=transforms)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        pin_memory=True, num_workers=num_workers,
        worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        pin_memory=True, num_workers=num_workers,
        worker_init_fn=seed_worker, generator=g,
    )

    class ModelArgs:
        pass

    model_args = ModelArgs()
    model_args.num_features = num_features
    model_args.num_hidden = 512
    model_args.num_layers = 5
    model_args.batchnorm = False
    model_args.activation = "prelu"
    model_args.concat_hidden = True
    model_args.num_classes = num_classes
    model_args.bottleneck_dim = bottleneck_dim
    model_args.dropout = dropout
    model_args.inter_layer_dropout = inter_layer_dropout

    model = build_node_finetune_model(model_args).to(device)
    load_pretrained_into_adapter(pretrained_checkpoint, model, device=device)
    setup_adapter_training(model)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=0,
    )

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    best_val_f1 = 0.0
    patience_counter = 0

    for epoch in range(100):
        train_one_epoch(model, train_loader, optimizer, criterion, device, num_classes)
        val_metrics = evaluate(model, val_loader, criterion, device, num_classes)

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return best_val_f1


def objective(trial, args, fold_data, device):
    """Run all folds with the same HPs, return mean val macro-F1."""

    bottleneck_dim = trial.suggest_categorical(
        "bottleneck_dim", [16, 32, 64, 128],
    )
    lr = trial.suggest_float("lr", 1e-6, 1e-3, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.7, step=0.1)
    inter_layer_dropout = trial.suggest_float(
        "inter_layer_dropout", 0.0, 0.3, step=0.05,
    )
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    patience = trial.suggest_int("patience", 15, 40, step=5)

    fold_f1s = []
    for fold_idx, fd in enumerate(fold_data):
        f1 = run_one_fold(
            fd["train_paths"], fd["val_paths"],
            bottleneck_dim, lr, dropout, inter_layer_dropout,
            batch_size, patience,
            fd["node_mean"], fd["node_std"], fd["edge_mean"], fd["edge_std"],
            fd["class_weights"], fd["num_features"], args.num_classes,
            args.pretrained_checkpoint, args.seed, args.num_workers, device,
        )
        fold_f1s.append(f1)

        # Prune unpromising trials early based on partial fold scores.
        trial.report(np.mean(fold_f1s), fold_idx)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    mean_f1 = np.mean(fold_f1s)
    trial.set_user_attr("fold_f1s", [round(f, 4) for f in fold_f1s])
    return mean_f1


def main():
    args = get_args()
    os.makedirs(args.save_folder, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    set_random_seed(args.seed)

    # Data --- PanNuke uses 3 folder-defined folds; NuCLS uses 5 CSV-defined folds.
    if args.pannuke_mode:
        fold_ids = [1, 2, 3]
        def _get_fold(fold):
            return load_pannuke_fold(
                panuke_root=args.data_folder,
                magnification=args.pannuke_magnification,
                held_out_fold=fold,
                seed=args.split_seed,
                tissue_filter=args.tissue_filter,
            )
    else:
        if args.fold_dir is None:
            raise ValueError("NuCLS mode requires --fold_dir")
        fold_ids = [1, 2, 3, 4, 5]
        all_pt_files = sorted([
            os.path.join(args.data_folder, f)
            for f in os.listdir(args.data_folder) if f.endswith(".pt")
        ])
        def _get_fold(fold):
            return load_fold_split(
                all_pt_files, args.fold_dir, fold, seed=args.split_seed,
            )

    fold_data = []
    for fold in fold_ids:
        print(f"\nPreparing fold {fold}...")
        train_paths, val_paths, test_paths = _get_fold(fold)
        node_mean, node_std, edge_mean, edge_std = compute_normalization_stats(train_paths)
        class_weights = compute_class_weights(train_paths, args.num_classes, device)
        sample_raw = torch.load(train_paths[0], weights_only=False)
        num_features = int(sample_raw.x.shape[1])

        fold_data.append({
            "train_paths": train_paths,
            "val_paths": val_paths,
            "test_paths": test_paths,
            "node_mean": node_mean,
            "node_std": node_std,
            "edge_mean": edge_mean,
            "edge_std": edge_std,
            "class_weights": class_weights,
            "num_features": num_features,
        })

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        study_name="adaptergnn_allfolds",
    )

    study.optimize(
        lambda trial: objective(trial, args, fold_data, device),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    # Results
    print("\n===== BEST TRIAL =====")
    best = study.best_trial
    print(f"  Mean Val F1: {best.value:.4f}")
    print(f"  Per-fold F1: {best.user_attrs.get('fold_f1s', 'N/A')}")
    print(f"  Params: {best.params}")

    # Save
    results = {
        "best_mean_val_f1": best.value,
        "best_fold_f1s": best.user_attrs.get("fold_f1s"),
        "best_params": best.params,
        "all_trials": [
            {
                "number": t.number,
                "value": t.value,
                "params": t.params,
                "fold_f1s": t.user_attrs.get("fold_f1s"),
                "state": str(t.state),
            }
            for t in study.trials
        ],
    }
    with open(os.path.join(args.save_folder, "optuna_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {args.save_folder}/optuna_results.json")
    print(f"\nRun best config:")
    p = best.params
    print(
        f"  --bottleneck_dim {p['bottleneck_dim']} --lr {p['lr']:.6e} "
        f"--dropout {p['dropout']:.1f} "
        f"--inter_layer_dropout {p['inter_layer_dropout']:.2f} "
        f"--batch_size {p['batch_size']} --patience {p['patience']}"
    )


if __name__ == "__main__":
    main()
