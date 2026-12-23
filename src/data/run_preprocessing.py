# Run the data preprocessing pipeline. Step IDs: 01, 02, 03, 03b, 04, 04b, 05.
# Directory flags default to <output_root>/<step_name>; run --help for the full list.
#
# python run_preprocessing.py --input_path IMAGES --output_root OUT \
#     --clinical_data_path CLIN --split_csv_path OUT/sample_split.csv
# python run_preprocessing.py ... --steps 03b,04,05

import os
import sys
import subprocess
import fire

ALL_STEP_IDS = ("01", "02", "03", "03b", "04", "04b", "05")


def main(
    input_path: str,
    output_root: str,
    clinical_data_path: str,
    split_csv_path: str,
    num_gpus: int = 0,
    dist_threshold: int = 100,
    no_edge_features: bool = False,
    steps: str = "",
    # Directory overrides — default to <output_root>/<conventional_name>
    seg_path: str = "",
    feat_path: str = "",
    graph_path: str = "",
    edge_feat_path: str = "",
    dataset_path: str = "",
    norm_path: str = "",
    # Sharding for step 03b
    shard_index: int = 0,
    num_shards: int = 1,
):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    python = sys.executable

    # Resolve paths: use explicit override if provided, else default
    seg_path = seg_path or os.path.join(output_root, "01_segmented_cells")
    feat_path = feat_path or os.path.join(output_root, "02_features")
    graph_path = graph_path or os.path.join(output_root, "03_graphs")
    edge_feat_path = edge_feat_path or os.path.join(output_root, "03b_edge_features")
    dataset_path = dataset_path or os.path.join(output_root, "04_dataset")
    norm_path = norm_path or os.path.join(output_root, "normalization.json")

    # Determine which steps to run
    if steps:
        selected = [s.strip() for s in steps.split(",")]
        invalid = set(selected) - set(ALL_STEP_IDS)
        if invalid:
            print(f"ERROR: unknown step IDs: {invalid}")
            print(f"Valid IDs: {', '.join(ALL_STEP_IDS)}")
            sys.exit(1)
        run_steps = set(selected)
    else:
        run_steps = set(ALL_STEP_IDS)
        if no_edge_features:
            run_steps.discard("03b")

    # Include edge features in step 04 if:
    #   - 03b is being run in this invocation, OR
    #   - an explicit --edge_feat_path was provided (i.e. features already exist)
    include_edge_features = "03b" in run_steps or edge_feat_path != os.path.join(output_root, "03b_edge_features")

    print("==============================================")
    print(" GrapHist — Data Preprocessing Pipeline")
    print("==============================================")
    print(f"Input images:     {input_path}")
    print(f"Output root:      {output_root}")
    print(f"Clinical data:    {clinical_data_path}")
    print(f"Split CSV:        {split_csv_path}")
    print(f"Num GPUs:         {num_gpus} (0 = auto-detect)")
    print(f"Dist threshold:   {dist_threshold}")
    print(f"Steps to run:     {', '.join(s for s in ALL_STEP_IDS if s in run_steps)}")
    print(f"Seg path:         {seg_path}")
    print(f"Feat path:        {feat_path}")
    print(f"Graph path:       {graph_path}")
    print(f"Edge feat path:   {edge_feat_path}")
    print(f"Dataset path:     {dataset_path}")
    print(f"Norm path:        {norm_path}")
    print("==============================================")
    print()

    # Build the full step registry (order matters)
    step4_args = [
        "--feat_path", feat_path,
        "--edge_path", graph_path,
        "--clinical_data_path", clinical_data_path,
        "--output_path", dataset_path,
        "--shard_index", str(shard_index),
        "--num_shards", str(num_shards),
    ]
    if include_edge_features:
        step4_args += ["--edge_feat_path", edge_feat_path]

    all_steps = [
        (
            "01",
            "Step 01: Cell Segmentation",
            "01_cell_segmentation.py",
            [
                "--input_path", input_path,
                "--output_path", seg_path,
            ],
        ),
        (
            "02",
            "Step 02: Cell Feature Extraction",
            "02_cell_feature_extraction.py",
            [
                "--input_path", input_path,
                "--seg_path", seg_path,
                "--output_path", feat_path,
                "--num_gpus", str(num_gpus),
            ],
        ),
        (
            "03",
            "Step 03: Graph Construction",
            "03_graph_construction.py",
            [
                "--feat_path", feat_path,
                "--output_path", graph_path,
                "--dist_threshold", str(dist_threshold),
            ],
        ),
        (
            "03b",
            "Step 03b: Edge Feature Extraction",
            "03b_edge_feature_extraction.py",
            [
                "--input_path", input_path,
                "--seg_path", seg_path,
                "--graph_path", graph_path,
                "--output_path", edge_feat_path,
                "--num_gpus", str(num_gpus),
                "--shard_index", str(shard_index),
                "--num_shards", str(num_shards),
            ],
        ),
        (
            "04",
            "Step 04: Dataset Preparation",
            "04_save_dataset.py",
            step4_args,
        ),
        (
            "04b",
            "Step 04b: Merge Shard Labels",
            "04b_merge_sample_labels.py",
            ["--output_path", dataset_path],
        ),
        (
            "05",
            "Step 05: Compute Normalization",
            "05_compute_normalization.py",
            [
                "--graph_path", dataset_path,
                "--sample_csv_path", os.path.join(dataset_path, "sample_labels_rich.csv"),
                "--split_csv_path", split_csv_path,
                "--output_path", norm_path,
            ],
        ),
    ]

    # Run selected steps in order
    for step_id, name, script, args in all_steps:
        if step_id not in run_steps:
            print(f"[{name}] — SKIPPED")
            print()
            continue

        print(f"[{name}]")
        cmd = [python, os.path.join(script_dir, script)] + args
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"ERROR: {name} failed with exit code {result.returncode}")
            sys.exit(result.returncode)
        print()

    print("==============================================")
    print(" Preprocessing complete!")
    print(f" Dataset:        {dataset_path}")
    print(f" Normalization:  {norm_path}")
    print("==============================================")


if __name__ == "__main__":
    fire.Fire(main)
