# Prepare a SPIDER organ (raw HistAI download) for the GrapHist preprocessing pipeline.
#
# python make_spider_patch_input.py \
#     --metadata_json $RAW/metadata.json \
#     --images_dir $RAW/images \
#     --out_input_dir $WORK/input \
#     --out_csv_dir $WORK [--limit N] [--copy]

import os
import csv
import json
import fire


def main(metadata_json, images_dir, out_input_dir, out_csv_dir,
         limit=0, copy=False, shuffle=False, seed=0):
    with open(metadata_json) as f:
        records = json.load(f)
    # metadata.json is ordered by class/split, so a raw --limit yields a
    # degenerate single-class, single-split subset. --shuffle makes a small
    # --limit representative (multiple classes + both splits) for smoke tests.
    # The full run (no --limit) is unaffected by ordering.
    if shuffle:
        import random
        random.Random(seed).shuffle(records)
    if limit:
        records = records[:limit]

    os.makedirs(out_input_dir, exist_ok=True)
    os.makedirs(out_csv_dir, exist_ok=True)

    labels, splits = [], []
    seen = set()
    n_link, n_dup, n_missing = 0, 0, 0

    for rec in records:
        img = rec["image_name"]                 # central patch filename
        stem = os.path.splitext(img)[0]         # sample_id
        if stem in seen:
            n_dup += 1
            continue
        src = os.path.join(images_dir, img)
        if not os.path.exists(src):
            n_missing += 1
            continue
        seen.add(stem)

        folder = os.path.join(out_input_dir, stem)
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, img)
        if not os.path.exists(dst):
            if copy:
                import shutil
                shutil.copy(src, dst)
            else:
                os.symlink(os.path.abspath(src), dst)
            n_link += 1

        labels.append({"sample_id": stem, "label": rec["class"]})
        splits.append({"sample_id": stem, "split": rec.get("split", "train")})

    with open(os.path.join(out_csv_dir, "sample_labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "label"]); w.writeheader(); w.writerows(labels)
    with open(os.path.join(out_csv_dir, "sample_split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "split"]); w.writeheader(); w.writerows(splits)

    n_tr = sum(s["split"] == "train" for s in splits)
    classes = sorted(set(l["label"] for l in labels))
    print(f"records={len(records)} unique_central={len(seen)} linked={n_link} "
          f"dup={n_dup} missing_img={n_missing}")
    print(f"train={n_tr} test={len(splits)-n_tr} n_classes={len(classes)}")
    print(f"classes: {classes}")
    print(f"input tree -> {out_input_dir}")
    print(f"CSVs       -> {out_csv_dir}/(sample_labels.csv, sample_split.csv)")


if __name__ == "__main__":
    fire.Fire(main)
