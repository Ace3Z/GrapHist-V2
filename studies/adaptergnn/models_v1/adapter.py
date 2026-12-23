import torch
import torch.nn as nn
import torch.nn.functional as F

from .acm_gin import ACM_GIN_model
from .acm_gin_adapter import ACM_GIN_Adapter


class AdapterBottleneck(nn.Module):
    """AdapterGNN bottleneck: Linear(down) -> ReLU -> Linear(up, zero-init) -> BN.

    Matches AdapterGNN (Li et al., 2023) chem/adapterGNN.py:
        torch.nn.Sequential(
            torch.nn.Linear(emb_dim, bottleneck_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(bottleneck_dim, emb_dim),
            torch.nn.BatchNorm1d(emb_dim)
        )
        torch.nn.init.zeros_(...weight)   # up-projection weight
        torch.nn.init.zeros_(...bias)     # up-projection bias

    Supports asymmetric in_dim/out_dim (needed at GrapHist layer 0: 96 -> 512).
    """

    def __init__(self, in_dim: int, out_dim: int, bottleneck_dim: int):
        super().__init__()
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        # Zero-init so adapter output is exactly zero at init (both weight AND
        # bias, matching AdapterGNN).
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.up(self.act(self.down(x))))


class AdapterACMGIN(nn.Module):
    """Wraps a pre-trained ACM_GIN_model with 2-branch alpha-guided adapters.

    Forward at layer i:
        mixed, alpha_cat, x_aggr = adapter_convs[i](x, edge_index, edge_attr)
        alpha_cat = alpha_cat.detach()                         # coefficient guide
        b1 = 1 - (alpha_cat[:, 0:1] + alpha_cat[:, 1:2]) / 2   # (N, 1)
        b2 =     (alpha_cat[:, 0:1] - alpha_cat[:, 1:2]) / 2   # (N, 1)
        correction = b1 * identity_adapters[i](x) + b2 * aggr_adapters[i](x_aggr)
        x = mixed + correction
        if inter_layer_dropout > 0:
            x = F.dropout(x, inter_layer_dropout, training=self.training)
    """

    def __init__(
        self,
        backbone: ACM_GIN_model,
        bottleneck_dim: int = 64,
        inter_layer_dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(backbone, ACM_GIN_model):
            raise TypeError(
                f"backbone must be ACM_GIN_model, got {type(backbone).__name__}"
            )
        if inter_layer_dropout < 0.0 or inter_layer_dropout >= 1.0:
            raise ValueError(
                f"inter_layer_dropout must be in [0, 1), got {inter_layer_dropout}"
            )
        self.backbone = backbone
        self.num_layers = backbone.num_layers
        self.inter_layer_dropout = float(inter_layer_dropout)
        hidden_dim = backbone.hidden_dim
        out_dim = backbone.out_dim

        # Infer layer-0 input dim from the first channel MLP (for asymmetric
        # layer 0 where in_dim != hidden_dim).
        layer0_in_dim = backbone.nns_lowpass[0][0].in_features

        # Per-layer adapter-aware convs (share refs to the backbone's nn
        # modules; no reset_parameters inside).
        self.adapter_convs = nn.ModuleList()
        for i in range(self.num_layers):
            self.adapter_convs.append(
                ACM_GIN_Adapter(
                    nn_lowpass=backbone.nns_lowpass[i],
                    nn_highpass=backbone.nns_highpass[i],
                    nn_fullpass=backbone.nns_fullpass[i],
                    nn_lowpass_proj=backbone.nns_lowpass_proj[i],
                    nn_highpass_proj=backbone.nns_highpass_proj[i],
                    nn_fullpass_proj=backbone.nns_fullpass_proj[i],
                    nn_mix=backbone.nns_mix[i],
                )
            )

        # Two bottleneck adapters per layer: identity branch (on x) and
        # aggregation branch (on A_rw @ x). NO learnable gating.
        self.identity_adapters = nn.ModuleList()
        self.aggr_adapters = nn.ModuleList()
        for i in range(self.num_layers):
            node_in_dim = layer0_in_dim if i == 0 else hidden_dim
            conv_out_dim = out_dim if i == self.num_layers - 1 else hidden_dim

            self.identity_adapters.append(
                AdapterBottleneck(node_in_dim, conv_out_dim, bottleneck_dim)
            )
            # x_aggr at layer i has the same dim as the input to that layer.
            self.aggr_adapters.append(
                AdapterBottleneck(node_in_dim, conv_out_dim, bottleneck_dim)
            )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        return_hidden: bool = False,
    ):
        outs = []
        for i in range(self.num_layers):
            mixed, alpha_cat, x_aggr = self.adapter_convs[i](
                x=x, edge_index=edge_index, edge_weight=edge_attr
            )

            # alpha_cat is used as a coefficient guide, not a signal.
            # Detaching means no gradient reaches the backbone's nn_mix /
            # nn_*_proj through this path. Their weights are frozen, but
            # their biases train (setup_adapter_training), so the
            # coefficients still change through the backbone's own output.
            alpha_cat = alpha_cat.detach()

            b1 = 1.0 - (alpha_cat[:, 0:1] + alpha_cat[:, 1:2]) / 2.0  # (N, 1)
            b2 = (alpha_cat[:, 0:1] - alpha_cat[:, 1:2]) / 2.0        # (N, 1)

            correction = (
                b1 * self.identity_adapters[i](x)
                + b2 * self.aggr_adapters[i](x_aggr)
            )
            x = mixed + correction

            # Inter-layer dropout (matches AdapterGNN: applied on every layer
            # including the last, after adapter residuals).
            if self.inter_layer_dropout > 0.0:
                x = F.dropout(
                    x, p=self.inter_layer_dropout, training=self.training,
                )

            outs.append(x)

        if return_hidden:
            return x, outs
        return x


class NodeAdapterGraphHist(nn.Module):
    """End-to-end fine-tuning model for NODE-level (cell-level) classification.

    No graph pooling; the classifier is applied per-node.
    """

    def __init__(
        self,
        encoder: ACM_GIN_model,
        encoder_to_decoder: nn.Linear,
        num_classes: int,
        bottleneck_dim: int = 64,
        dropout: float = 0.5,
        concat_hidden: bool = False,
        inter_layer_dropout: float = 0.0,
    ):
        super().__init__()
        self.adapted_encoder = AdapterACMGIN(
            encoder,
            bottleneck_dim=bottleneck_dim,
            inter_layer_dropout=inter_layer_dropout,
        )
        self.encoder_to_decoder = encoder_to_decoder
        self._concat_hidden = concat_hidden

        clf_in_dim = encoder_to_decoder.out_features
        self.classifier = nn.Sequential(
            nn.Linear(clf_in_dim, clf_in_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(clf_in_dim // 2, num_classes),
        )

    def _encode(self, x, edge_index, edge_attr):
        if self._concat_hidden:
            _, all_hidden = self.adapted_encoder(
                x, edge_index, edge_attr, return_hidden=True,
            )
            enc_rep = torch.cat(all_hidden, dim=1)
        else:
            enc_rep = self.adapted_encoder(x, edge_index, edge_attr)
        return self.encoder_to_decoder(enc_rep)

    def forward(self, batch):
        x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr
        rep = self._encode(x, edge_index, edge_attr)
        return self.classifier(rep)

    def embed(self, x, edge_index, edge_attr, batch):
        return self._encode(x, edge_index, edge_attr)


# ---------------------------------------------------------------------------
# Freeze / unfreeze utilities
# ---------------------------------------------------------------------------

def setup_adapter_training(model):
    """PEFT training set: adapters + backbone BN + backbone biases + proj + head.

    Matches AdapterGNN (Li et al., chem/finetune.py model_param_group) with the
    v2 change of no learnable gating.
    """
    for p in model.parameters():
        p.requires_grad = False

    # Both branches of the adapter.
    for p in model.adapted_encoder.identity_adapters.parameters():
        p.requires_grad = True
    for p in model.adapted_encoder.aggr_adapters.parameters():
        p.requires_grad = True

    # Backbone BatchNorm params (AdapterGNN: batch_norms.* — no-op here because
    # GrapHist's ACM-GIN backbone is constructed with batchnorm=False).
    for module in model.adapted_encoder.backbone.modules():
        if isinstance(module, nn.BatchNorm1d):
            for p in module.parameters():
                p.requires_grad = True

    # Backbone Linear biases (AdapterGNN: 'mlp' in name and bias).
    for module in model.adapted_encoder.backbone.modules():
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.requires_grad = True

    # Projection and classifier.
    for p in model.encoder_to_decoder.parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True


def setup_head_only(model):
    """Diagnostic baseline: only the projection + classifier are trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.encoder_to_decoder.parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True


def setup_full_finetuning(model):
    """Baseline: unfreeze everything."""
    for p in model.parameters():
        p.requires_grad = True


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

class UnexpectedCheckpointKeysError(RuntimeError):
    """Raised when a pre-trained checkpoint has unexpected keys that don't map.

    We fail loudly rather than silently ignoring unexpected keys, because a
    silent mismatch typically indicates the checkpoint is from a different
    architecture version.
    """


def load_pretrained_into_adapter(
    checkpoint_path: str,
    model: nn.Module,
    device: str = "cpu",
    strict_unexpected: bool = True,
):
    """Load a PreModel (GrapHist pre-training) checkpoint into an adapter model.

    Remaps `encoder.*` -> `adapted_encoder.backbone.*`, and loads
    `encoder_to_decoder.*` as-is. All other pre-training-only keys (decoder,
    enc_mask_token) are explicitly skipped.

    Missing keys are EXPECTED (adapter bottlenecks, adapter BNs, classifier,
    backbone BN running stats if any — all initialized fresh).

    Parameters
    ----------
    checkpoint_path : str
        Path to a .pt file with a 'model_state_dict' key holding the PreModel
        state (as saved by src/train/pretrain.py).
    model : nn.Module
        A NodeAdapterGraphHist instance to receive the weights.
    device : str
        Device to load the checkpoint onto for the intermediate step.
    strict_unexpected : bool
        If True (default), raise UnexpectedCheckpointKeysError when the
        checkpoint has keys that don't map cleanly. Set to False only if you
        know the checkpoint contains extra state that should be skipped.

    Returns
    -------
    missing : List[str]
        Parameter names that the checkpoint did NOT provide (e.g. adapter
        parameters, classifier weights — all expected for fine-tuning).
    unexpected : List[str]
        Parameter names in the checkpoint that the model did NOT accept.
        Empty when strict_unexpected=True and no error was raised.
    """
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint at {checkpoint_path} has no 'model_state_dict' key; "
            f"got keys={list(checkpoint.keys())}."
        )
    pretrained_state = checkpoint["model_state_dict"]

    new_state = {}
    skipped_prefixes = ("decoder.", "enc_mask_token")  # pre-training-only
    for key, value in pretrained_state.items():
        if key.startswith("encoder."):
            new_key = key.replace("encoder.", "adapted_encoder.backbone.", 1)
            new_state[new_key] = value
        elif key.startswith("encoder_to_decoder."):
            new_state[key] = value
        elif key.startswith(skipped_prefixes):
            # Expected to be absent in the fine-tuning model.
            continue
        else:
            # Anything else is an unexpected key category.
            new_state[key] = value

    missing, unexpected = model.load_state_dict(new_state, strict=False)

    if strict_unexpected and unexpected:
        raise UnexpectedCheckpointKeysError(
            f"Checkpoint has {len(unexpected)} unexpected key(s) that do not "
            f"map onto the fine-tuning model: {unexpected[:10]}"
            f"{'...' if len(unexpected) > 10 else ''}. "
            f"Pass strict_unexpected=False to ignore."
        )

    return missing, unexpected
