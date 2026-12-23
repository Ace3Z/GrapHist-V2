# This code was used to generate cell-level embeddings from pre-trained DINOv2, MAE, and
# UNI models.

import os
import sys
import timm
import torch
import argparse
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, SequentialSampler
from PIL import Image
from skimage.draw import polygon2mask
from skimage.transform import resize
from tqdm import tqdm

# dinov2 and vision_mae are GitHub-only and not installed by env.yaml. The README
# puts DINOv2's inner `dinov2` package at the repository root (so `dinov2.layers`,
# which DINOv2 imports itself, resolves) and the MAE clone at `vision_mae/`, whose
# `models_mae` imports `util.*` from its own folder. Each is imported only when
# its model type is used, so UNI needs neither.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(_REPO_ROOT)
sys.path.append(os.path.join(_REPO_ROOT, "vision_mae"))

# Root holding the preprocessed datasets and the pretrained baseline checkpoints.
# Set DATA_HOME to point this at your own copy; the fallback is the cluster path
# the published baseline features were generated from.
_DATA_HOME_DEFAULT = "/path/to/data"


def data_home():
    root = os.environ.get("DATA_HOME")
    if not root:
        root = _DATA_HOME_DEFAULT
        print(f"[WARN] DATA_HOME not set, falling back to {root}", file=sys.stderr)
    return root


class SkimageHalfIf20x:
    def __init__(self, magnification: int):
        self.magnification = magnification

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.magnification != "20":
            return img
        arr = np.array(img)
        arr_ds = resize(
            arr,
            (arr.shape[0] // 2, arr.shape[1] // 2, arr.shape[2]),
            anti_aliasing=True,
            preserve_range=True,
        ).astype(arr.dtype)
        return Image.fromarray(arr_ds)


def get_args_parser():

    parser = argparse.ArgumentParser("Cell-level embedding generation", add_help=False)

    parser.add_argument(
        "--model_type",
        default="UNI",
        choices=["DINOv2", "MAE", "UNI"],
    )
    parser.add_argument("--dataset", default="panuke")
    parser.add_argument("--fold_num", default=1)
    parser.add_argument("--magnification", choices=["20", "40"], default="20")

    known_args, _ = parser.parse_known_args()
    model_type = known_args.model_type
    dataset = known_args.dataset
    fold_num = known_args.fold_num
    magnification = known_args.magnification
    root = data_home()

    parser.add_argument(
        "--dataset_path",
        default=f"{root}/{dataset}/processed/fold_{fold_num}/images",
    )
    parser.add_argument(
        "--seg_path",
        default=f"{root}/{dataset}/processed/fold_{fold_num}/images_nuclei/all",
    )

    if model_type == "DINOv2":
        parser.add_argument("--model", default="vit_small")
        parser.add_argument(
            "--checkpoint",
            default=f"{root}/output_dir_dino_small/model_final.rank_0.pth",
        )
        parser.add_argument(
            "--output_dir",
            default=f"{root}/{dataset}/processed/fold_{fold_num}/DINO_ViTs_224_features_{magnification}x",
        )

    elif model_type == "MAE":
        parser.add_argument("--model", default="mae_vit_small_patch16")
        parser.add_argument(
            "--checkpoint",
            default=f"{root}/output_dir_mae_small/checkpoint-99.pth",
        )
        parser.add_argument(
            "--output_dir",
            default=f"{root}/{dataset}/processed/fold_{fold_num}/MAE_ViTs_224_features_{magnification}x",
        )

    elif model_type == "UNI":
        parser.add_argument("--model", default="vit_large_patch16_224")
        parser.add_argument(
            "--checkpoint",
            default=f"{root}/ml4science/vit_large_patch16_224.dinov2.uni_mass100k/pytorch_model.bin",
        )
        parser.add_argument(
            "--output_dir",
            default=f"{root}/{dataset}/processed/fold_{fold_num}/UNI_224_features_{magnification}x",
        )

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    parser.add_argument("--data_input_dim", default=256)
    parser.add_argument("--model_input_dim", default=224)
    parser.add_argument("--batch_size", default=128)
    parser.add_argument("--num_workers", default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)

    return parser


def forward_features_without_cls(model, images, model_type):
    with torch.inference_mode():
        if model_type == "DINOv2":
            feature = model.forward_features(images)["x_norm_patchtokens"]
            return feature
        elif model_type == "MAE":
            feature, _, _ = model.forward_encoder(images, mask_ratio=0.0)
            return feature[:, 1:, :]
        elif model_type == "UNI":
            feature = model.forward_features(images) # [B, N+1, D]
            return feature[:, 1:, :] # [B, N, D] (dropped the cls token), keeping only the patch tokens
        else:
            raise ValueError(f"Unsupported model type: {model_type}")


def tokens_to_grid(tokens, target_hw):
    B, N, D = tokens.shape
    H = W = int(round(N**0.5)) # square grid
    assert H * W == N, f"Tokens do not form a square grid: N={N}"
    fmap = tokens.permute(0, 2, 1).reshape(B, D, H, W)  # [B, D, H, W]
    upsample = nn.Upsample(size=target_hw, mode="nearest")
    return upsample(fmap) # the result is a dense feature map


def generate_embeddings(args):

    device = torch.device(args.device)

    # Set seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Autotuner picks the fastest conv algorithm per shape, which can differ
    # between runs. Harmless for feature extraction (differences are at float
    # noise level); set CUDNN_BENCHMARK=0 for bitwise-repeatable output.
    cudnn.benchmark = os.environ.get("CUDNN_BENCHMARK", "1") != "0"

    # Expected input size
    input_hw = (args.model_input_dim, args.model_input_dim)  # keep 224x224

    # Get normalization values based on dataset name
    norm_values = {"mean": [0.7696, 0.5870, 0.7090], "std": [0.1814, 0.2305, 0.1752]}

    # Create transform for dataset
    transform = transforms.Compose(
        [
            SkimageHalfIf20x(args.magnification),
            transforms.Resize(tuple([224, 224])),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_values["mean"], std=norm_values["std"]),
        ]
    )

    # Create dataset
    dataset = datasets.ImageFolder(args.dataset_path, transform=transform)
    print(f"Dataset loaded from {args.dataset_path} with {len(dataset)} images")

    # Create model
    print(f"Loading model {args.model_type} and {args.model}...")
    if args.model_type == "DINOv2":
        from dinov2.models import vision_transformer
        model_func = getattr(vision_transformer, args.model)
        model = model_func()
    elif args.model_type == "MAE":
        import models_mae
        model = models_mae.__dict__[args.model]()
    elif args.model_type == "UNI":
        model = timm.create_model(
            args.model,
            img_size=224,
            patch_size=16,
            init_values=1e-5,
            num_classes=0, # no classification head, feature extractor only
            dynamic_img_size=True,
        )
    else:
        raise ValueError(f"Unsupported model type: {args.model_type}")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    _ = model.load_state_dict(checkpoint, strict=True)

    model.to(device)
    model.eval()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Created output directory: {args.output_dir}")

    sampler = SequentialSampler(dataset)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler=sampler,
        shuffle=False,
        pin_memory=True,
    )
    indices = list(sampler)
    cursor = 0

    with torch.inference_mode():
        for imgs, _ in tqdm(loader):
            B = imgs.size(0)
            batch_indices = indices[cursor : cursor + B]
            cursor += B

            imgs = imgs.to(device)

            # 1) Patch tokens [B, N, D]
            tokens = forward_features_without_cls(model, imgs, args.model_type)

            # 2) Dense pixel map [B, D, H, W] with H=W=args.model_input_dim
            grid = tokens_to_grid(tokens, target_hw=input_hw)

            # 3) Per-image processing
            for b, ds_idx in enumerate(batch_indices):
                img_path, _ = dataset.samples[ds_idx]
                stem = os.path.splitext(os.path.basename(img_path))[0]
                coords_path = os.path.join(args.seg_path, f"{stem}_coords.npy")
                lbls_path = os.path.join(args.seg_path, f"{stem}_probs.csv")
                out_npz = os.path.join(args.output_dir, f"{stem}.npz")

                # Load cell segmentation coordinates
                cell_polygon = np.load(coords_path)
                s = float(args.model_input_dim) / float(args.data_input_dim)
                coords = np.transpose(cell_polygon, (0, 2, 1)) * s  # (C, N, 2)

                curr_grid = grid[b]  # [D,H,W]
                H, W = curr_grid.shape[1], curr_grid.shape[2]

                cell_embs = []
                for xy in coords:
                    xy = np.rint(xy)
                    mask = polygon2mask((H, W), xy)
                    mask_t = torch.from_numpy(mask).to(curr_grid.device)
                    emb = curr_grid[:, mask_t].mean(dim=1).detach().cpu().numpy()
                    cell_embs.append(emb)

                if len(cell_embs) == 0:
                    print(f"Skip {stem}: no cells found.")
                    continue

                embedding = np.stack(cell_embs, axis=0)  # [C,D]
                lbl_df = pd.read_csv(lbls_path)
                labels = lbl_df["label_id"]
                valid_indices = labels != -1
                embedding = embedding[valid_indices]
                labels = labels[valid_indices].to_numpy()
                np.savez(out_npz, embedding=embedding, label=labels)


if __name__ == "__main__":

    args = get_args_parser().parse_args()

    print("\n===== EMBEDDING GENERATION =====")
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")
    print("================================\n")

    generate_embeddings(args)
