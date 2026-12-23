# Build sample_labels_rich.csv + sample_split.csv for a cell-level dataset fold.
#
# python make_cell_split.py \
#     --graph_dir /.../rgb_new_graph_dataset_with_edge_features_super \
#     --fold_train_csv /.../train_test_splits/fold_1_train.csv \
#     --fold_test_csv /.../train_test_splits/fold_1_test.csv

import os
import glob
import fire
import torch
import pandas as pd


def main(graph_dir, fold_train_csv, fold_test_csv,
         slide_col="slide_name", id_sep="_id-", out_dir=None):
    out_dir = out_dir or graph_dir
    train_slides = set(pd.read_csv(fold_train_csv)[slide_col].astype(str))
    test_slides = set(pd.read_csv(fold_test_csv)[slide_col].astype(str))

    pts = sorted(glob.glob(os.path.join(graph_dir, "**", "*.pt"), recursive=True))
    labels, splits, n_skip = [], [], 0
    for p in pts:
        sid = str(torch.load(p, weights_only=False).sample_id)
        slide = sid.split(id_sep)[0]
        if slide in train_slides:
            sp = "train"
        elif slide in test_slides:
            sp = "test"
        else:
            n_skip += 1
            continue
        labels.append({"sample_id": sid, "graph_path": os.path.abspath(p), "label": 0})
        splits.append({"sample_id": sid, "split": sp})

    pd.DataFrame(labels).to_csv(os.path.join(out_dir, "sample_labels_rich.csv"), index=False)
    pd.DataFrame(splits).to_csv(os.path.join(out_dir, "sample_split.csv"), index=False)
    n_tr = sum(s["split"] == "train" for s in splits)
    n_te = len(splits) - n_tr
    print(f"{len(pts)} graphs -> train {n_tr}, test {n_te}, skipped (slide not in fold) {n_skip}")
    print(f"wrote sample_labels_rich.csv + sample_split.csv to {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
