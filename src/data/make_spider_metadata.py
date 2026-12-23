# Build main_patch_sevda.py's metadata.csv for a SPIDER organ.
#
# python make_spider_metadata.py \
#     --rich_csv $WORK/04_dataset/sample_labels_rich.csv \
#     --split_csv $WORK/sample_split.csv \
#     --out_csv $WORK/metadata.csv

import os
import csv
import fire


def main(rich_csv, split_csv, out_csv):
    # split: original per-patch sample_id (central stem) -> split
    split_of = {}
    with open(split_csv) as f:
        for r in csv.DictReader(f):
            split_of[r["sample_id"]] = r["split"]

    rows, n_missing_split = [], 0
    with open(rich_csv) as f:
        for r in csv.DictReader(f):
            orig = r["sample_id"]                       # central patch stem
            gstem = os.path.splitext(os.path.basename(r["graph_path"]))[0]
            sp = split_of.get(orig)
            if sp is None:
                n_missing_split += 1
                continue
            rows.append({"sample_id": gstem, "split": sp, "label": r["label"]})

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "split", "label"])
        w.writeheader(); w.writerows(rows)

    n_tr = sum(r["split"] == "train" for r in rows)
    print(f"metadata rows={len(rows)} train={n_tr} test={len(rows)-n_tr} "
          f"missing_split={n_missing_split} -> {out_csv}")


if __name__ == "__main__":
    fire.Fire(main)
