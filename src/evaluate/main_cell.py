import os
import glob
import json
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

from utils import set_random_seed


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_emb_dir", type=str, required=True)
    parser.add_argument("--test_emb_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--class_weight", type=str, default="balanced")

    return parser.parse_args()


def load_cell_embeddings(emb_dir):
    xs, ys = [], []
    all_npz_files = sorted(glob.glob(os.path.join(emb_dir, "*.npz")))

    for fp in tqdm(all_npz_files, desc="Loading embs"):
        data = np.load(fp)
        emb = np.asarray(data["embedding"])

        lbl = np.asarray(data["label"])
        if lbl.shape[0] != emb.shape[0]:
            raise ValueError(
                f"Label length {lbl.shape[0]} does not match num cells {emb.shape[0]} in {fp}"
            )

        xs.append(emb)
        ys.append(lbl)

    X = np.vstack(xs)
    y = np.concatenate(ys)
    return X, y


def train_and_eval_cell_level(
    X_train,
    y_train,
    X_test,
    y_test,
    C=1.0,
    max_iter=2000,
    class_weight="balanced",
    random_state=0,
):

    classes = np.unique(np.concatenate([y_train, y_test]))
    n_classes = len(classes)

    # Pipeline: Standardize → Logistic Regression
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),  # Uncomment if you want scaling
            (
                "logreg",
                LogisticRegression(
                    solver="lbfgs",
                    multi_class="multinomial",
                    C=C,
                    max_iter=max_iter,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)  # shape: [N, num_classes]

    # Compute metrics
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, digits=4, output_dict=True)

    # AUROC & AUPRC
    if n_classes == 2:
        # Binary case: use probability of positive class
        auroc = roc_auc_score(y_test, y_proba[:, 1])
        auprc = average_precision_score(y_test, y_proba[:, 1])
    else:
        # Multiclass: One-vs-Rest, macro-averaged
        auroc = roc_auc_score(
            y_test,
            y_proba,
            multi_class="ovr",
            average="macro",
        )
        auprc = average_precision_score(
            y_test,
            y_proba,
            average="macro",
        )

    # Print results
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {f1_macro:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"AUROC (macro OvR): {auroc:.4f}")
    print(f"AUPRC (macro OvR): {auprc:.4f}")
    print("\nPer-class report:")
    print(report_dict)

    cm_test = confusion_matrix(y_test, y_pred, labels=classes)
    print("\nTest confusion matrix (rows=true, cols=pred):\n", cm_test)

    # ===== SIMPLE BASELINES =====
    majority_class = classes[np.argmax([np.sum(y_train == c) for c in classes])]
    baseline_test_acc = float(np.mean(y_test == majority_class))
    print(
        f"\nMajority-class baseline on TEST (predict {majority_class}): {baseline_test_acc:.4f}"
    )

    # Build a structured result
    result = {
        "num_train_cells": int(X_train.shape[0]),
        "num_test_cells": int(X_test.shape[0]),
        "accuracy": float(acc),
        "macro_f1": float(f1_macro),
        "balanced_accuracy": float(balanced_acc),
        "auroc_macro_ovr": float(auroc),
        "auprc_macro_ovr": float(auprc),
        "classification_report": report_dict,
    }

    return result


def main():
    args = parse_arguments()

    set_random_seed(args.seed)
    print("Set random seed to", args.seed)

    # Load training data
    X_train, y_train = load_cell_embeddings(args.train_emb_dir)
    X_test, y_test = load_cell_embeddings(args.test_emb_dir)

    result = train_and_eval_cell_level(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        C=args.C,
        max_iter=args.max_iter,
        class_weight=args.class_weight,
        random_state=args.seed,
    )

    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    results_path = os.path.join(args.save_dir, "test_metrics.json")
    with open(results_path, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Test metrics saved to {results_path}")


if __name__ == "__main__":
    main()
