#!/usr/bin/env python
# Load a released checkpoint under the architecture the environment selects and run
# one forward pass on synthetic input. A mismatch between weights and architecture
# surfaces here as a key or shape error instead of as quietly wrong embeddings.
#
# python experiments/check_checkpoint.py --checkpoint /path/to/graphist_V2.pt

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "train"))
from models import build_model  # noqa: E402


def str2bool(v):
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


class Args:
    """Mirrors what run_generate_embs.sh passes, read from the same variables."""
    encoder = decoder = "acm_gineconv"
    num_features = 96
    num_edge_features = 75
    num_hidden = 512
    num_layers = 5
    concat_hidden = True
    activation = "prelu"
    loss_fn = "sce"
    alpha_l = 3
    mask_rate = 0.5
    replace_rate = 0.1
    drop_edge_rate = 0.0
    batchnorm = False
    encoder_norm = os.environ.get("ENCODER_NORM", "layer")
    input_norm = os.environ.get("INPUT_NORM", "none")
    edge_distance_in_proj = str2bool(os.environ.get("EDGE_DISTANCE_IN_PROJ", "False"))
    vicreg_var_weight = 0.0
    vicreg_cov_weight = 0.0
    vicreg_gamma = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--nodes", type=int, default=40)
    args = ap.parse_args()

    print(f"  checkpoint            {args.checkpoint}")
    print(f"  encoder_norm          {Args.encoder_norm}")
    print(f"  edge_distance_in_proj {Args.edge_distance_in_proj}")
    print(f"  concat_hidden         {Args.concat_hidden}")

    model = build_model(Args())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    print(f"  encoder params        {n_enc/1e6:.2f} M")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  missing keys          {len(missing)}")
    print(f"  unexpected keys       {len(unexpected)}")
    if missing or unexpected:
        for k in list(missing)[:5]:
            print(f"      missing:    {k}")
        for k in list(unexpected)[:5]:
            print(f"      unexpected: {k}")
        raise SystemExit("[FAIL] checkpoint does not match this architecture")

    # One forward pass, so a shape error cannot hide behind a successful load.
    model.eval()
    n = args.nodes
    x = torch.randn(n, Args.num_features)
    ei = torch.stack([torch.arange(n).repeat_interleave(2) % n,
                      torch.arange(2 * n) % n])
    ea = torch.rand(ei.shape[1], Args.num_edge_features)
    batch = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        emb = model.embed(x, ei, ea, batch)
    finite = bool(torch.isfinite(emb).all())
    print(f"  embed output          {tuple(emb.shape)}  finite={finite}")
    if not finite or emb.shape[0] != n:
        raise SystemExit("[FAIL] forward pass produced an unusable embedding")
    print("  RESULT                OK: weights and architecture agree")


if __name__ == "__main__":
    main()
