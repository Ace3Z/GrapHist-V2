# Repair SPIDER graphs whose node features are missing the 'probability' column.
#
# python run_preprocessing.py \
#     --input_path <WORK>/input \
#     --output_root <WORK> \
#     --clinical_data_path <WORK> \
#     --split_csv_path <WORK>/sample_split.csv \
#     --steps 05
#
# python fix_spider_node_probability.py \
#     --dataset_dir /.../spider/breast/04_dataset \
#     --feat_dir /.../spider/breast/02_features

import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch

META = {"center_X", "center_Y", "center_X_micron", "center_Y_micron",
        "cell_id", "row_id"}


def feat_csv(feat_dir, sid):
    hits = glob.glob(os.path.join(feat_dir, sid, "*_features_20x.csv"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True, help="04_dataset (the .pt graphs)")
    ap.add_argument("--feat_dir", required=True, help="02_features (the cell CSVs)")
    ap.add_argument("--target_dim", type=int, default=96)
    args = ap.parse_args()

    graphs = sorted(glob.glob(os.path.join(args.dataset_dir, "*.pt")))
    print(f"{len(graphs)} graphs in {args.dataset_dir}")

    # --- sanity check on the first not-yet-patched graph ---
    for gp in graphs:
        g = torch.load(gp, weights_only=False)
        if g.x.shape[1] == args.target_dim:
            continue
        sid = str(g.sample_id)
        csv = feat_csv(args.feat_dir, sid)
        assert csv is not None, f"no feature CSV for {sid}"
        df = pd.read_csv(csv)  # NO index_col -> keeps 'probability' as column 0
        assert "probability" in df.columns, f"'probability' not in {csv}"
        featcols = [c for c in df.columns if c not in META and c != "probability"]
        xcsv = np.nan_to_num(df[featcols].to_numpy(np.float32), nan=0.0)
        xg = g.x.numpy()
        ok = xg.shape == xcsv.shape and np.allclose(xg, xcsv, atol=1e-3)
        print(f"[sanity] {sid}: graph x {xg.shape} vs csv feats {xcsv.shape} -> aligned={ok}")
        assert ok, "node/feature order mismatch -- ABORTING, do not patch"
        break

    patched = skipped = bad = 0
    for gp in graphs:
        g = torch.load(gp, weights_only=False)
        if g.x.shape[1] == args.target_dim:
            skipped += 1
            continue
        sid = str(g.sample_id)
        csv = feat_csv(args.feat_dir, sid)
        if csv is None:
            bad += 1
            continue
        prob = pd.read_csv(csv)["probability"].to_numpy(np.float32)
        if prob.shape[0] != g.x.shape[0]:
            bad += 1
            continue
        prob_t = torch.from_numpy(np.nan_to_num(prob, nan=0.0)).unsqueeze(1)
        g.x = torch.cat([prob_t, g.x], dim=1)  # prepend -> matches training order
        torch.save(g, gp)
        patched += 1

    print(f"patched={patched} skipped(already {args.target_dim})={skipped} "
          f"missing/mismatch={bad}")


if __name__ == "__main__":
    main()
