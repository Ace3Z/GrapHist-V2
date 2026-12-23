import torch.nn as nn

from .edcoder import PreModel
from .acm_gin import ACM_GIN_model
from .adapter import NodeAdapterGraphHist


def build_model(args):
    num_heads = args.num_heads
    num_out_heads = args.num_out_heads
    num_hidden = args.num_hidden
    num_layers = args.num_layers
    residual = args.residual
    attn_drop = args.attn_drop
    in_drop = args.in_drop
    norm = args.norm
    negative_slope = args.negative_slope
    encoder_type = args.encoder
    decoder_type = args.decoder
    mask_rate = args.mask_rate
    drop_edge_rate = args.drop_edge_rate
    replace_rate = args.replace_rate
    batchnorm = args.batchnorm

    activation = args.activation
    loss_fn = args.loss_fn
    alpha_l = args.alpha_l
    concat_hidden = args.concat_hidden
    num_features = args.num_features
    num_edge_features = args.num_edge_features

    model = PreModel(
        in_dim=int(num_features),
        edge_in_dim=int(num_edge_features),
        num_hidden=int(num_hidden),
        num_layers=num_layers,
        nhead=num_heads,
        nhead_out=num_out_heads,
        activation=activation,
        feat_drop=in_drop,
        attn_drop=attn_drop,
        negative_slope=negative_slope,
        residual=residual,
        encoder_type=encoder_type,
        decoder_type=decoder_type,
        mask_rate=mask_rate,
        norm=norm,
        loss_fn=loss_fn,
        drop_edge_rate=drop_edge_rate,
        replace_rate=replace_rate,
        alpha_l=alpha_l,
        concat_hidden=concat_hidden,
        batchnorm=batchnorm,
    )
    return model


def build_node_finetune_model(args):
    """Build AdapterGNN model for NODE-level (cell-level) classification."""
    num_hidden = int(args.num_hidden)
    num_layers = args.num_layers
    num_features = int(args.num_features)
    concat_hidden = args.concat_hidden

    encoder = ACM_GIN_model(
        in_dim=num_features,
        out_dim=num_hidden,
        num_layers=num_layers,
        hidden_dim=num_hidden,
        batchnorm=args.batchnorm,
        activation=args.activation,
    )

    if concat_hidden:
        encoder_to_decoder = nn.Linear(num_hidden * num_layers, num_hidden, bias=False)
    else:
        encoder_to_decoder = nn.Linear(num_hidden, num_hidden, bias=False)

    model = NodeAdapterGraphHist(
        encoder=encoder,
        encoder_to_decoder=encoder_to_decoder,
        num_classes=args.num_classes,
        bottleneck_dim=args.bottleneck_dim,
        dropout=args.dropout,
        concat_hidden=concat_hidden,
        inter_layer_dropout=getattr(args, "inter_layer_dropout", 0.0),
    )
    return model
