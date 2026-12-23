# Build sample_labels_rich.csv + sample_split.csv from explicit train/test graph dirs.
#
# python make_split_from_dirs.py \
#     --out_dir /.../_cellsplit_20x_testfold3 \
#     --train_dirs "/.../fold_1/..._with_edge_features_20x,/.../fold_2/..._with_edge_features_20x" \
#     --test_dirs "/.../fold_3/..._with_edge_features_20x"

import os
import glob
import fire
import torch
import pandas as pd


def main(out_dir, train_dirs, test_dirs, filter_prefix=""):
    os.makedirs(out_dir, exist_ok=True)
    labels, splits = [], []
    seen = {}
    n_filtered = 0
    for split, dirs in (("train", train_dirs), ("test", test_dirs)):
        for d in str(dirs).split(","):
            d = d.strip()
            if not d:
                continue
            pts = sorted(glob.glob(os.path.join(d, "**", "*.pt"), recursive=True))
            if not pts:
                print(f"WARNING: no .pt found in {d}")
            for p in pts:
                sid = str(torch.load(p, weights_only=False).sample_id)
                if filter_prefix and not sid.startswith(filter_prefix):
                    n_filtered += 1
                    continue
                seen[sid] = seen.get(sid, 0) + 1
                labels.append({"sample_id": sid, "graph_path": os.path.abspath(p), "label": 0})
                splits.append({"sample_id": sid, "split": split})

    dups = {k: v for k, v in seen.items() if v > 1}
    if dups:
        print(f"WARNING: {len(dups)} duplicate sample_ids across dirs (e.g. "
              f"{list(dups)[:3]}). Their .npz outputs will collide -- add a fold "
              f"prefix before embedding.")

    pd.DataFrame(labels).to_csv(os.path.join(out_dir, "sample_labels_rich.csv"), index=False)
    pd.DataFrame(splits).to_csv(os.path.join(out_dir, "sample_split.csv"), index=False)
    n_tr = sum(s["split"] == "train" for s in splits)
    msg = f"train {n_tr}, test {len(splits) - n_tr}, unique_ids {len(seen)}"
    if filter_prefix:
        msg += f", filtered_out {n_filtered} (kept prefix '{filter_prefix}')"
    print(msg + f" -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
