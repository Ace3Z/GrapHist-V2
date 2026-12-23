import os
import json
import wandb
import torch
import argparse
import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Plotting is optional: never let a missing matplotlib block the actual
# MIL run / wandb logging. The PNG artifact is a nice-to-have on top of the
# wandb line_series charts.
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except Exception:  # pragma: no cover - env without matplotlib
    _HAS_MPL = False
from collections import Counter
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold

from mil.utils import DefaultMILGraph, DefaultAttentionModule
from utils import (
    EmbeddingsDataset,
    EarlyStopping,
    set_random_seed,
    seed_worker,
    get_classifier,
)


def parse_arguments():
    parser = argparse.ArgumentParser()

    # INPUT DATASET
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
    )
    # MODEL PARAMETERS
    parser.add_argument(
        "--mask_rate",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--replace_rate",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--input_dim",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default="attentive",
        choices=["attentive", "additive", "conjunctive"],
        help="Classifier type",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["ins-prob", None],
        help="Mode for the classifier",
    )
    parser.add_argument(
        "--emb_norm",
        type=str,
        default="none",
        choices=["none", "l2", "robust"],
        help=(
            "Embedding normalization before MIL: 'none' (raw), 'l2' (per-tile "
            "unit norm), or 'robust' (per-feature median/MAD z-score fit on "
            "train). Mitigates the gineconv embedding-magnitude blow-up."
        ),
    )
    # DATA PATHS
    parser.add_argument("--label_path", type=str, required=True)
    parser.add_argument(
        "--train_data_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        required=True,
    )
    # WORKING AND SAVE DIRECTORIES
    parser.add_argument(
        "--project_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
    )
    # TRAINING DETAILS
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for training"
    )
    parser.add_argument(
        "--n_splits", type=int, default=5, help="Number of splits for cross-validation"
    )
    parser.add_argument(
        "--patience", type=int, default=15, help="Patience for early stopping"
    )
    parser.add_argument(
        "--delta", type=float, default=1e-2, help="Delta for early stopping"
    )

    return parser.parse_args()


def save_fold_loss_plot(config_tag, fold_history, save_dir, log_y=True,
                        title_note="", out_name=None):
    """Save a train/val loss figure with one clean curve per fold.

    fold_history is a list of dicts, one per fold, each with keys
    ``"fold"``, ``"epoch"``, ``"train_loss"``, ``"val_loss"``. The y-axis is
    log-scaled by default because MIL loss spikes span orders of magnitude.

    ``title_note`` is prepended to the figure title (e.g. a "⭐ BEST" marker);
    ``out_name`` overrides the PNG filename stem (defaults to ``config_tag``).
    Returns the path to the written PNG (or None if there is nothing to plot
    or matplotlib is unavailable).
    """
    if not fold_history or not _HAS_MPL:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    for ax, key, label in zip(axes, ("train_loss", "val_loss"),
                              ("Train loss", "Val loss")):
        for h in fold_history:
            ax.plot(h["epoch"], h[key], linewidth=1.6, label=f"fold {h['fold']}")
        ax.set_title(label)
        ax.set_xlabel("epoch")
        ax.set_ylabel(label + (" (log)" if log_y else ""))
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    title = f"{title_note} {config_tag}".strip() if title_note else config_tag
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()

    plot_dir = os.path.join(save_dir, "loss_curves")
    os.makedirs(plot_dir, exist_ok=True)
    out_path = os.path.join(plot_dir, f"{out_name or config_tag}.png")
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def train(
    device,
    criterion,
    optimizer,
    train_loader,
    model,
):
    model.train()
    train_loss = 0.0
    train_true = []
    train_pred = []

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        preds = model(batch.x, torch.bincount(batch.batch))
        loss = criterion(preds["bag_logits"], batch.y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_true.extend(batch.y.detach().cpu().numpy())
        train_pred.extend(
            torch.argmax(torch.softmax(preds["bag_logits"], dim=-1), dim=1)
            .detach()
            .cpu()
            .numpy()
        )

    mean_train_loss = train_loss / len(train_loader)
    train_f1 = f1_score(y_true=train_true, y_pred=train_pred, average="macro")

    return {"train_loss": mean_train_loss, "train_f1": train_f1}


def evaluate(
    device,
    criterion,
    val_loader,
    model,
):
    model.eval()
    val_loss = 0.0
    val_true = []
    val_pred = []

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            preds = model(batch.x, torch.bincount(batch.batch))
            loss = criterion(preds["bag_logits"], batch.y)
            val_loss += loss.item()
            val_true.extend(batch.y.detach().cpu().numpy())
            val_pred.extend(
                torch.argmax(torch.softmax(preds["bag_logits"], dim=-1), dim=1)
                .detach()
                .cpu()
                .numpy()
            )

    mean_val_loss = val_loss / len(val_loader)
    val_f1 = f1_score(y_true=val_true, y_pred=val_pred, average="macro")

    return {"val_loss": mean_val_loss, "val_f1": val_f1}


def main():
    args = parse_arguments()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    g = torch.Generator()
    g.manual_seed(args.seed)
    set_random_seed(args.seed)
    print("Set random seed to", args.seed)

    # Create dataset and splits
    print(f"Embedding normalization (emb_norm): {args.emb_norm}")
    train_dataset = EmbeddingsDataset(
        args.train_data_path, args.label_path, args.input_dim,
        emb_norm=args.emb_norm,
    )
    n_classes = train_dataset.num_labels
    args.output_dim = n_classes

    train_dataset_indices = list(range(len(train_dataset)))
    train_labels = [
        train_dataset.label_to_index[label] for label in train_dataset.label_strings
    ]

    # TEST reuses TRAIN's fitted stats (for 'robust') so normalization is never
    # fit on test data; 'none'/'l2' carry no stats (norm_stats stays None).
    test_dataset = EmbeddingsDataset(
        args.test_data_path, args.label_path, args.input_dim,
        emb_norm=args.emb_norm, norm_stats=train_dataset.norm_stats,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialize StratifiedKFold
    kf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    # Hyper parameter search
    attn_hidden_dim_list = [128, 256]
    clf_hidden_dim_list = [[], [args.input_dim]]

    dropout_list = [0.2, 0.5]
    lr_list = [0.001, 0.01]

    best_val_f1 = -float("inf")
    best_models = []
    saved_model_paths = []
    best_config_tag = None
    best_fold_history = []
    os.makedirs(args.save_dir, exist_ok=True)

    for clf_hidden_dim in clf_hidden_dim_list:
        for attn_hidden_dim in attn_hidden_dim_list:
            for dropout in dropout_list:
                for learning_rate in lr_list:
                    print(
                        f"Running experiment with clf_hidden_dim={clf_hidden_dim}, attn_hidden_dim={attn_hidden_dim}, dropout={dropout}, learning_rate={learning_rate}"
                    )

                    args.hidden_dim = clf_hidden_dim
                    args.hidden_dim_att = [attn_hidden_dim]
                    args.dropout = dropout
                    args.lr = learning_rate

                    fold_val_f1_list = []
                    fold_models = []

                    # One wandb run per CONFIG (all folds share it) so the
                    # per-fold loss curves can be overlaid on a single chart
                    # instead of scattering 5 separate runs per config.
                    clf_tag = "x".join(map(str, clf_hidden_dim)) or "none"
                    config_tag = (
                        f"{args.dataset}-{args.classifier}-emb{args.emb_norm}-"
                        f"clf{clf_tag}-attn{attn_hidden_dim}-"
                        f"drop{dropout}-lr{learning_rate}"
                    )
                    wandb.init(
                        project=os.environ.get("WANDB_PROJECT", "graphist-mil"),
                        config=args,
                        dir=args.project_dir,
                        name=config_tag,
                        group=config_tag,
                        reinit=True,
                    )
                    # x-axis = epoch for every per-fold loss series. wandb only
                    # accepts a glob as a SUFFIX (e.g. "*"), not "fold*/*".
                    try:
                        wandb.define_metric("epoch")
                        wandb.define_metric("*", step_metric="epoch")
                    except Exception as e:
                        print(f"wandb define_metric skipped: {e}", flush=True)

                    # Per-config history for the one-curve-per-fold plot.
                    fold_history = []

                    for fold, (train_fold_indices, val_fold_indices) in enumerate(
                        kf.split(train_dataset_indices, train_labels)
                    ):
                        print(f"Fold {fold+1}")

                        train_dataset_fold = Subset(train_dataset, train_fold_indices)
                        val_dataset_fold = Subset(train_dataset, val_fold_indices)

                        train_labels_fold = [
                            train_labels[i] for i in train_fold_indices
                        ]
                        train_class_counts_fold = Counter(train_labels_fold)

                        class_counts = np.array(
                            [
                                train_class_counts_fold.get(i, 0)
                                for i in range(n_classes)
                            ]
                        )
                        class_weights = 1.0 / class_counts
                        sample_weights = np.array(
                            [class_weights[t] for t in train_labels_fold]
                        )
                        sample_weights = torch.from_numpy(sample_weights).double()
                        sampler = WeightedRandomSampler(
                            sample_weights,
                            len(sample_weights),
                            replacement=True,
                            generator=g,
                        )

                        classifier = get_classifier(args)
                        pointer = DefaultAttentionModule(
                            args.input_dim, args.hidden_dim_att
                        )
                        model = DefaultMILGraph(
                            pointer=pointer, classifier=classifier
                        ).to(device)

                        train_loader = DataLoader(
                            train_dataset_fold,
                            batch_size=args.batch_size,
                            sampler=sampler,
                            worker_init_fn=seed_worker,
                            generator=g,
                        )
                        val_loader = DataLoader(
                            val_dataset_fold,
                            batch_size=args.batch_size,
                            shuffle=False,
                            worker_init_fn=seed_worker,
                            generator=g,
                        )

                        criterion = nn.CrossEntropyLoss()
                        optimizer = optim.Adam(model.parameters(), lr=args.lr)
                        scheduler = optim.lr_scheduler.StepLR(
                            optimizer, step_size=args.epochs / 10, gamma=0.5
                        )
                        early_stopping = EarlyStopping(
                            patience=args.patience, delta=args.delta
                        )

                        hist = {"fold": fold + 1, "epoch": [],
                                "train_loss": [], "val_loss": []}

                        for epoch in tqdm(range(args.epochs)):
                            train_log_dict = train(
                                device=device,
                                criterion=criterion,
                                optimizer=optimizer,
                                train_loader=train_loader,
                                model=model,
                            )

                            val_log_dict = evaluate(
                                device=device,
                                criterion=criterion,
                                val_loader=val_loader,
                                model=model,
                            )

                            scheduler.step()

                            early_stopping(val_log_dict["val_loss"], model)

                            hist["epoch"].append(epoch + 1)
                            hist["train_loss"].append(train_log_dict["train_loss"])
                            hist["val_loss"].append(val_log_dict["val_loss"])

                            # Namespace by fold so each fold is its own series
                            # (one clean curve per fold), all on a shared epoch
                            # x-axis within this config's run.
                            fold_key = f"fold{fold + 1}"
                            wandb.log({
                                "epoch": epoch + 1,
                                f"{fold_key}/train_loss": train_log_dict["train_loss"],
                                f"{fold_key}/train_f1": train_log_dict["train_f1"],
                                f"{fold_key}/val_loss": val_log_dict["val_loss"],
                                f"{fold_key}/val_f1": val_log_dict["val_f1"],
                                f"{fold_key}/es_counter": early_stopping.counter,
                                "lr": optimizer.param_groups[0]["lr"],
                            })

                            # Option A: also surface the per-epoch MIL losses to
                            # the RunAI logs for quick inspection without the UI.
                            print(
                                f"[clf_h={clf_hidden_dim} attn_h={attn_hidden_dim} "
                                f"drop={dropout} lr={learning_rate}] "
                                f"fold {fold+1} epoch {epoch+1:3d}/{args.epochs} | "
                                f"train_loss={train_log_dict['train_loss']:.4f} "
                                f"train_f1={train_log_dict['train_f1']:.3f} | "
                                f"val_loss={val_log_dict['val_loss']:.4f} "
                                f"val_f1={val_log_dict['val_f1']:.3f} | "
                                f"es_counter={early_stopping.counter}/{args.patience}",
                                flush=True,
                            )

                            if early_stopping.early_stop:
                                print(
                                    f"Early stopping triggered at epoch {epoch+1} "
                                    f"(best val_loss={-early_stopping.best_score:.4f})",
                                    flush=True,
                                )
                                break

                        if not early_stopping.early_stop:
                            print("Training completed without early stopping")

                        fold_history.append(hist)

                        early_stopping.load_best_model(model)
                        fold_models.append(model)
                        best_val_log_dict = evaluate(
                            device=device,
                            criterion=criterion,
                            val_loader=val_loader,
                            model=model,
                        )
                        fold_val_f1_list.append(best_val_log_dict["val_f1"])

                    # --- per-config finalisation: one curve per fold ---
                    # Combined multi-line wandb charts (all folds on one plot).
                    try:
                        wandb.log({
                            "train_loss_per_fold": wandb.plot.line_series(
                                xs=[h["epoch"] for h in fold_history],
                                ys=[h["train_loss"] for h in fold_history],
                                keys=[f"fold{h['fold']}" for h in fold_history],
                                title=f"Train loss per fold — {config_tag}",
                                xname="epoch",
                            ),
                            "val_loss_per_fold": wandb.plot.line_series(
                                xs=[h["epoch"] for h in fold_history],
                                ys=[h["val_loss"] for h in fold_history],
                                keys=[f"fold{h['fold']}" for h in fold_history],
                                title=f"Val loss per fold — {config_tag}",
                                xname="epoch",
                            ),
                        })
                    except Exception as e:
                        print(f"wandb line_series logging failed: {e}", flush=True)

                    # Matplotlib PNG fallback/artifact saved alongside results.
                    plot_path = save_fold_loss_plot(
                        config_tag, fold_history, args.save_dir
                    )
                    if plot_path is not None:
                        print(f"Saved per-fold loss plot to {plot_path}", flush=True)
                        try:
                            wandb.log({"loss_curves": wandb.Image(plot_path)})
                        except Exception:
                            pass

                    wandb.finish()

                    mean_val_f1 = np.mean(fold_val_f1_list)
                    if mean_val_f1 > best_val_f1:
                        best_val_f1 = mean_val_f1
                        best_config_tag = config_tag
                        best_fold_history = fold_history
                        best_f1_config = {
                            "mean_val_f1": best_val_f1,
                            "attn_hidden_dim": attn_hidden_dim,
                            "clf_hidden_dim": clf_hidden_dim,
                            "dropout": dropout,
                            "learning_rate": learning_rate,
                        }
                        best_models = []
                        saved_model_paths = []
                        for fold_idx, fold_model in enumerate(fold_models, start=1):
                            model_path = os.path.join(
                                args.save_dir, f"best_model_fold{fold_idx}.pt"
                            )
                            torch.save(fold_model.state_dict(), model_path)
                            saved_model_paths.append(model_path)
                            best_models.append(fold_model)

    if not best_models:
        raise RuntimeError(
            "No best models were selected during hyperparameter search and cannot run testing."
        )

    test_metrics = {
        "test_loss": [],
        "test_f1": [],
    }

    for fold in range(args.n_splits):
        model = best_models[fold]

        test_log_dict = evaluate(
            device=device,
            criterion=criterion,
            val_loader=test_loader,
            model=model,
        )

        mean_test_loss = test_log_dict["val_loss"]
        test_f1 = test_log_dict["val_f1"]

        print(
            f"Fold {fold+1} Test Results: Loss: {mean_test_loss:.4f}, F1 Score: {test_f1:.4f}"
        )
        test_metrics["test_loss"].append(mean_test_loss)
        test_metrics["test_f1"].append(test_f1)

    test_loss_mean = np.mean(test_metrics["test_loss"])
    test_loss_std = np.std(test_metrics["test_loss"])
    test_f1_mean = np.mean(test_metrics["test_f1"])
    test_f1_std = np.std(test_metrics["test_f1"])

    print(
        f"Test Results: Loss: {test_loss_mean:.4f} ± {test_loss_std:.4f}, F1 Score: {test_f1_mean:.4f} ± {test_f1_std:.4f}"
    )

    # ---- Summary wandb run: winning config + test results ----
    # A dedicated run so the best config and its test metrics live in one
    # place (the per-config runs are already finished by now).
    try:
        summary_name = f"{args.dataset}-{args.classifier}-emb{args.emb_norm}-SUMMARY"
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "graphist-mil"),
            config=args,
            dir=args.project_dir,
            name=summary_name,
            group=f"{args.dataset}-{args.classifier}-emb{args.emb_norm}",
            reinit=True,
        )

        # ⭐ Winning config's per-fold loss curves, marked as best, in media.
        best_plot = save_fold_loss_plot(
            best_config_tag or "best",
            best_fold_history,
            args.save_dir,
            title_note="★ BEST CONFIG —",
            out_name=f"BEST_{best_config_tag or 'config'}",
        )
        if best_plot is not None:
            wandb.log({"best_config_loss_curves": wandb.Image(best_plot)})

        # Per-fold test results table (mirrors the console "Fold N Test ...").
        test_table = wandb.Table(columns=["fold", "test_loss", "test_f1"])
        for i, (tl, tf) in enumerate(
            zip(test_metrics["test_loss"], test_metrics["test_f1"]), start=1
        ):
            test_table.add_data(i, tl, tf)
        wandb.log({"test_results_table": test_table})

        # Per-fold test F1 bar chart.
        try:
            bar_tbl = wandb.Table(
                data=[[f"fold{i+1}", v]
                      for i, v in enumerate(test_metrics["test_f1"])],
                columns=["fold", "test_f1"],
            )
            wandb.log({"test_f1_per_fold": wandb.plot.bar(
                bar_tbl, "fold", "test_f1", title="Test F1 per fold")})
        except Exception as e:
            print(f"wandb bar chart skipped: {e}", flush=True)

        # Scalar summary (shows in the run's Summary / overview).
        wandb.summary["best_config"] = best_config_tag
        wandb.summary["best_mean_val_f1"] = best_val_f1
        wandb.summary["test_loss_mean"] = test_loss_mean
        wandb.summary["test_loss_std"] = test_loss_std
        wandb.summary["test_f1_mean"] = test_f1_mean
        wandb.summary["test_f1_std"] = test_f1_std
        wandb.summary["test_f1_summary"] = (
            f"{test_f1_mean:.4f} ± {test_f1_std:.4f}"
        )
        wandb.summary["test_loss_summary"] = (
            f"{test_loss_mean:.4f} ± {test_loss_std:.4f}"
        )
        for k, v in best_f1_config.items():
            wandb.summary[f"best/{k}"] = v

        wandb.finish()
    except Exception as e:
        print(f"wandb summary run skipped: {e}", flush=True)

    results = {
        "test_loss": {"mean": test_loss_mean, "std": test_loss_std},
        "test_f1": {"mean": test_f1_mean, "std": test_f1_std},
        "best_val_config": best_f1_config,
        "saved_model_paths": saved_model_paths,
    }

    os.makedirs(args.save_dir, exist_ok=True)
    results_path = os.path.join(args.save_dir, "test_metrics.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Test metrics saved to {results_path}")


if __name__ == "__main__":
    main()
