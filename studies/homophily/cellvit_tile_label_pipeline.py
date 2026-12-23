# Deploy CellViT++/SAM-H/nucls_super labelling onto existing StarDist tile graphs.

from __future__ import annotations
import argparse, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm
from torch_geometric.data import Data

PATCH = 16
SOURCE_MPP = 0.5
TARGET_MPP = 0.25
SCALE = SOURCE_MPP / TARGET_MPP  # 2
MATCH_RADIUS_UP_PX = 15.0  # in MPP=0.25 px ; equiv 7.5 um in source px

LABEL_MAP = {0: "tumor_any", 1: "nonTIL_stromal", 2: "sTIL", 3: "other_nucleus"}

def warn(ctx, expected, got, fallback):
    print(f"[WARN] {ctx}: expected={expected}, got={got}, fallback={fallback}", flush=True)

def _uni_root() -> Path:
    """Root holding MP_raw, the CellViT++ checkout and its weights.

    Every path below is also settable individually on the command line; MP_UNI
    exists so one variable relocates the whole layout.
    """
    val = os.environ.get("MP_UNI")
    if not val:
        default = Path.home() / "uni"
        print(f"[WARN] MP_UNI not set, falling back to {default}", file=sys.stderr)
        return default
    return Path(val)


def parse_args():
    uni = _uni_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["bach", "bracs", "breakhis"])
    ap.add_argument("--data_root", default=str(uni / "MP_raw"))
    ap.add_argument("--cellvit_repo", default=str(uni / "CellViT-Plus-Plus"))
    ap.add_argument("--sam_h_weights", default=str(uni / "CellViT_weights/CellViT-SAM-H-x40.pth"))
    ap.add_argument("--nucls_super_pth", default=str(uni / "CellViT-Plus-Plus/checkpoints/classifier/sam-h/nucls_super.pth"))
    ap.add_argument("--max_tiles", type=int, default=None, help="Smoke-test cap.")
    ap.add_argument("--offset", type=int, default=0, help="Skip this many tiles before starting (for chunked runs).")
    ap.add_argument("--sid_only", type=str, default=None, help="Restrict to a single sid.")
    ap.add_argument("--workspace", default=str(Path.home() / "scratch/cellvit_label_run"))
    ap.add_argument("--keep_workspace", action="store_true", help="Don't wipe workspace at start.")
    return ap.parse_args()

def cohort_dir(args):
    return Path(args.data_root) / {"bach": "BACH", "bracs": "BRACS", "breakhis": "BreakHis"}[args.cohort]

def discover_tiles(args):
    """Return list of (sid, X, Y, pt_path, png_path, csv_path)."""
    root = cohort_dir(args)
    pt_root = root / "tiles_new_graph_dataset_224"
    tile_root = root / "tiles"
    feat_root = root / "tiles_new_features_224"
    out = []
    pt_iter = sorted(pt_root.glob("*.pt"))
    for pt in pt_iter:
        m = re.match(r"(.+)_x(\d+)_y(\d+)\.pt$", pt.name)
        if not m:
            warn("discover_tiles", "filename like {sid}_x{X}_y{Y}.pt", pt.name, "skip")
            continue
        sid, X, Y = m.group(1), int(m.group(2)), int(m.group(3))
        if args.sid_only and sid != args.sid_only:
            continue
        png_candidates = list((tile_root / sid).glob(f"tile_*_x={X}_y={Y}_mpp=*.png"))
        csv_candidates = list((feat_root / sid).glob(f"tile_*_x={X}_y={Y}_mpp=*_features_20x.csv"))
        if not png_candidates:
            warn("discover_tiles", f"png x={X} y={Y} sid={sid}", "missing", "skip"); continue
        if not csv_candidates:
            warn("discover_tiles", f"feat csv x={X} y={Y} sid={sid}", "missing", "skip"); continue
        out.append((sid, X, Y, pt, png_candidates[0], csv_candidates[0]))
        if args.max_tiles and len(out) >= args.max_tiles + (args.offset if hasattr(args, 'offset') else 0):
            break
    if hasattr(args, 'offset') and args.offset:
        out = out[args.offset:]
    return out

def stage_tile(tile_png, feat_csv, out_img, out_lab):
    """Upsample tile MPP=0.5->0.25 + reflection-pad to square mult-16 + synthesise fake labels."""
    try:
        df = pd.read_csv(feat_csv)
    except Exception as e:
        warn("stage_tile", f"readable CSV {feat_csv.name}", repr(e)[:120], "skip tile")
        return 0
    if len(df) == 0:
        return 0
    try:
        with Image.open(tile_png) as im:
            arr = np.asarray(im.convert("RGB"))
    except Exception as e:
        warn("stage_tile", f"loadable PNG {tile_png.name}", repr(e)[:120], "skip tile")
        return 0
    h0, w0 = arr.shape[:2]
    arr_us = np.asarray(Image.fromarray(arr).resize((int(round(w0*SCALE)), int(round(h0*SCALE))), Image.BILINEAR))
    H, W = arr_us.shape[:2]
    target = ((max(H, W) + PATCH - 1) // PATCH) * PATCH
    pad_h, pad_w = target - H, target - W
    if pad_h or pad_w:
        arr_us = np.pad(arr_us, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    Image.fromarray(arr_us).save(out_img)
    # Fake labels: StarDist centroids scaled to upsampled coords
    df_lab = pd.DataFrame({
        # NOTE: CellViT++ stores centroid as (row, col) downstream (see
        # update_cell_dict_with_predictions:514). StarDist center_X (=row) / center_Y (=col).
        # Both in same order; no swap.
        "x": (df["center_X"] * SCALE).round().astype(int),
        "y": (df["center_Y"] * SCALE).round().astype(int),
        "super_classification": "tumor_any",
    })
    df_lab.to_csv(out_lab, index=False)
    return len(df_lab)

def run_inference(args, dataset_path, logdir):
    cmd = [sys.executable,
           str(Path(args.cellvit_repo) / "cellvit/training/evaluate/inference_cellvit_experiment_nucls.py"),
           "--logdir", str(logdir),
           "--dataset_path", str(dataset_path),
           "--classification_level", "super_classification",
           "--cellvit_path", args.sam_h_weights,
           "--gpu", "0"]
    print(f"[INFO] running: {chr(32).join(cmd)}", flush=True)
    # Stream upstream stdout/stderr live so its own tqdm progress bars show
    proc = subprocess.Popen(cmd, cwd=args.cellvit_repo, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line); sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        # OCELOT eval (in _calculate_pipeline_scores) can OOM on cohorts with millions
        # of cells; our patched cell_pred_dict.pt save runs BEFORE that step, so
        # accept exit!=0 as long as the file is present.
        cpd = logdir / "test_results" / "cell_pred_dict.pt"
        if cpd.exists():
            print(f"[WARN] inference exited {rc} but cell_pred_dict.pt is saved (likely "
                  f"OCELOT-eval OOM after our save patch); continuing", flush=True)
        else:
            raise RuntimeError(f"inference exited {rc}; no cell_pred_dict.pt")

def paste_labels_one_tile(sid, X, Y, pt_path, feat_csv, cell_pred_dict, out_pt_path, stats):
    """Read existing .pt, match StarDist centroids to CellViT cells, save subset graph with labels."""
    image_name = f"{sid}_x{X}_y{Y}"
    if image_name not in cell_pred_dict:
        warn("paste_labels", f"cell_pred_dict[{image_name}]", "missing", "skip tile")
        stats["skipped_no_cv"] += 1; return
    img_cells = cell_pred_dict[image_name]  # dict cell_idx -> {centroid, type, ...}
    if not img_cells:
        warn("paste_labels", f"non-empty cells for {image_name}", "0 cells", "skip tile")
        stats["skipped_no_cv"] += 1; return

    # CellViT predicted centroids + types (upsampled-px space)
    cv_xy = np.array([img_cells[k]["centroid"] for k in img_cells], dtype=np.float64)
    cv_types = np.array([img_cells[k]["type"] for k in img_cells], dtype=np.int64)
    # CellViT centroid convention is [x, y] (cf. 05_cellvit_inference.py:297)
    # already in (x, y); KD-tree against (x, y)

    # Existing graph
    data = torch.load(pt_path, weights_only=False)
    edge_index = data["edge_index"].cpu().numpy()
    x = data["x"].cpu().numpy()
    edge_attr = data["edge_attr"].cpu().numpy() if "edge_attr" in data else None
    n_nodes = x.shape[0]

    # StarDist centroids from feature CSV (CSV row order == graph node order, verified in 04_save_dataset.py)
    df = pd.read_csv(feat_csv)
    if len(df) != n_nodes:
        warn("paste_labels", f"CSV rows == graph nodes ({n_nodes})", f"{len(df)} CSV rows",
             "skip tile (alignment ambiguous)")
        stats["skipped_alignment"] += 1; return
    # NOTE: CellViT++ centroid stored as (row, col); StarDist center_X is row. Same order.
    sd_xy = np.stack([df["center_X"].to_numpy() * SCALE, df["center_Y"].to_numpy() * SCALE], axis=1)

    # KD-tree match: each StarDist node -> nearest CellViT cell within MATCH_RADIUS_UP_PX
    tree = cKDTree(cv_xy)
    dists, idx = tree.query(sd_xy, distance_upper_bound=MATCH_RADIUS_UP_PX)
    matched_mask = np.isfinite(dists) & (idx < len(cv_xy))
    n_matched = int(matched_mask.sum())
    n_dropped = int(n_nodes - n_matched)
    stats["n_nodes_total"] += n_nodes
    stats["n_matched"] += n_matched
    stats["n_dropped"] += n_dropped

    if n_matched == 0:
        warn("paste_labels", f"at least 1 matched node in {image_name}", "0", "skip tile")
        stats["skipped_no_match"] += 1; return

    # Drop unmatched nodes + re-index edges
    kept = np.where(matched_mask)[0]
    old2new = -np.ones(n_nodes, dtype=np.int64)
    old2new[kept] = np.arange(len(kept))
    src_old, dst_old = edge_index[0], edge_index[1]
    keep_edge = matched_mask[src_old] & matched_mask[dst_old]
    new_src = old2new[src_old[keep_edge]]
    new_dst = old2new[dst_old[keep_edge]]
    new_edge_index = np.stack([new_src, new_dst], axis=0)
    new_edge_attr = edge_attr[keep_edge] if edge_attr is not None else None
    new_x = x[kept]
    labels = cv_types[idx[matched_mask]]

    if n_dropped > 0.50 * n_nodes:
        warn("paste_labels", f"<=50% drop in {image_name}",
             f"{n_dropped}/{n_nodes} = {100.0*n_dropped/n_nodes:.1f}%", "SKIP tile (majority lost)")
        stats["skipped_majority_dropped"] = stats.get("skipped_majority_dropped", 0) + 1
        return
    if n_dropped > 0.20 * n_nodes:
        warn("paste_labels", f"<20% drop in {image_name}",
             f"{n_dropped}/{n_nodes} = {100.0*n_dropped/n_nodes:.1f}%", "saving anyway")

    new_data = Data(
        x=torch.tensor(new_x, dtype=torch.float32),
        edge_index=torch.tensor(new_edge_index, dtype=torch.int64),
        edge_attr=(torch.tensor(new_edge_attr, dtype=torch.float32) if new_edge_attr is not None else None),
        labels=torch.tensor(labels, dtype=torch.int64),  # plural; main_fat_tail prefers this key
    )
    # Preserve graph-level metadata as PyG attributes
    new_data.label = data.get("label") if isinstance(data, dict) else getattr(data, "label", None)
    new_data.sample_id = data.get("sample_id") if isinstance(data, dict) else getattr(data, "sample_id", None)
    new_data.wsi_x = data.get("wsi_x") if isinstance(data, dict) else getattr(data, "wsi_x", None)
    new_data.wsi_y = data.get("wsi_y") if isinstance(data, dict) else getattr(data, "wsi_y", None)
    new_data.n_stardist_total = int(n_nodes)
    new_data.n_matched = int(n_matched)
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_data, str(out_pt_path))

    cls_hist = dict(zip(*[a.tolist() for a in np.unique(labels, return_counts=True)]))
    for k, v in cls_hist.items():
        stats["class_hist"][k] = stats["class_hist"].get(k, 0) + v

def _preflight():
    """Surface an environment mismatch before staging, rather than mid-run."""
    missing = []
    for m in ("pycm", "albumentations", "torchstain", "torchmetrics", "ray"):
        try: __import__(m)
        except ImportError: missing.append(m)
    if missing:
        sys.exit(f"[FATAL] missing upstream deps in current env: {missing}. pip install them in the env that runs this wrapper.")

def main():
    _preflight()
    args = parse_args()
    workspace = Path(args.workspace)
    if not args.keep_workspace and workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    ds_root = workspace / "ds" / "test"
    img_dir = ds_root / "images"; lab_dir = ds_root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True); lab_dir.mkdir(parents=True, exist_ok=True)
    logdir = workspace / "logdir"
    (logdir / "checkpoints").mkdir(parents=True, exist_ok=True)
    target_pth = logdir / "checkpoints" / "model_best.pth"
    if not target_pth.exists():
        target_pth.symlink_to(args.nucls_super_pth)

    tiles = discover_tiles(args)
    print(f"[INFO] cohort={args.cohort}  tiles_to_process={len(tiles)}", flush=True)
    if not tiles:
        sys.exit("no tiles to process")

    # Stage all
    n_staged = 0; n_skipped_empty = 0
    for sid, X, Y, pt, png, csv in tqdm(tiles, desc="staging", unit="tile"):
        out_img = img_dir / f"{sid}_x{X}_y{Y}.png"
        out_lab = lab_dir / f"{sid}_x{X}_y{Y}.csv"
        n = stage_tile(png, csv, out_img, out_lab)
        if n == 0:
            warn("stage", f"non-empty StarDist for sid={sid}", "0", "skip")
            n_skipped_empty += 1
            out_img.unlink(missing_ok=True); out_lab.unlink(missing_ok=True)
            continue
        n_staged += 1
    print(f"[INFO] staged={n_staged}  skipped_empty={n_skipped_empty}", flush=True)
    if n_staged == 0:
        sys.exit("nothing staged")

    # Run inference
    run_inference(args, workspace / "ds", logdir)
    cpd_path = logdir / "test_results" / "cell_pred_dict.pt"
    if not cpd_path.exists():
        sys.exit(f"missing {cpd_path} — upstream patch not applied?")
    cell_pred_dict = torch.load(cpd_path, weights_only=False)
    print(f"[INFO] cell_pred_dict has {len(cell_pred_dict)} images, "
          f"sum cells = {sum(len(v) for v in cell_pred_dict.values())}", flush=True)

    # Paste labels
    out_root = cohort_dir(args) / "tiles_new_graph_dataset_224_cellvit_nucls_super"
    out_root.mkdir(parents=True, exist_ok=True)
    stats = {"n_nodes_total": 0, "n_matched": 0, "n_dropped": 0,
             "skipped_no_cv": 0, "skipped_no_match": 0, "skipped_alignment": 0,
             "skipped_majority_dropped": 0,
             "class_hist": {}}
    for sid, X, Y, pt, png, csv in tqdm(tiles, desc="paste labels", unit="tile"):
        out_pt = out_root / f"{sid}_x{X}_y{Y}.pt"
        paste_labels_one_tile(sid, X, Y, pt, csv, cell_pred_dict, out_pt, stats)

    # Summary
    n_tot = stats["n_nodes_total"] or 1
    summary = {
        "cohort": args.cohort,
        "tiles_processed": len(tiles),
        "n_stardist_nodes_total": stats["n_nodes_total"],
        "n_matched": stats["n_matched"],
        "n_dropped": stats["n_dropped"],
        "match_rate": stats["n_matched"] / n_tot,
        "skipped_no_cv_detection": stats["skipped_no_cv"],
        "skipped_no_match": stats["skipped_no_match"],
        "skipped_alignment_mismatch": stats["skipped_alignment"],
        "skipped_majority_dropped": stats.get("skipped_majority_dropped", 0),
        "class_distribution": {LABEL_MAP[k]: stats["class_hist"].get(k, 0) for k in sorted(LABEL_MAP.keys())},
        "label_map": LABEL_MAP,
        "out_root": str(out_root),
    }
    summary_path = cohort_dir(args) / "cellvit_nucls_super_log.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE] {json.dumps(summary, indent=2)}\n")

if __name__ == "__main__":
    main()
