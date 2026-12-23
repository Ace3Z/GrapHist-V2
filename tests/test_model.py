# Architecture contract. The released weights only load against one exact
# configuration, so these tests pin the parts that would silently break it.

import pytest

pytestmark = pytest.mark.fast

# The three settings whose absence either raises on load or, worse, yields an
# encoder of the wrong width that still loads.
LOAD_CRITICAL = ("concat_hidden", "encoder_norm", "edge_distance_in_proj")


def test_model_builds(model_args):
    from models import build_model
    assert build_model(model_args) is not None


def test_embedding_width_is_the_hidden_size(torch, small_model_args, synthetic_batch):
    from models import build_model
    m = build_model(small_model_args).eval()
    b = synthetic_batch
    with torch.no_grad():
        out = m.embed(b.x, b.edge_index, b.edge_attr, b.batch)
    assert out.shape == (b.x.shape[0], small_model_args.num_hidden)
    assert torch.isfinite(out).all()


def test_concat_hidden_widens_the_encoder_output(torch, small_model_args, synthetic_batch):
    """With concat_hidden the encoder emits num_layers x hidden before projection.

    Getting this wrong produces a (512, 512) projection instead of (2560, 512),
    which is the difference between the released weights loading and not.
    """
    from models import build_model

    small_model_args.concat_hidden = True
    wide = build_model(small_model_args)
    small_model_args.concat_hidden = False
    narrow = build_model(small_model_args)

    n = small_model_args.num_layers
    h = small_model_args.num_hidden
    assert wide.encoder_to_decoder.weight.shape == (h, h * n)
    assert narrow.encoder_to_decoder.weight.shape == (h, h)


def test_edge_distance_excluded_from_projection(torch, small_model_args):
    """With the flag off, column 0 (the distance) is an edge weight only, so the
    projection sees one fewer input feature."""
    from models import build_model

    small_model_args.edge_distance_in_proj = False
    off = build_model(small_model_args)
    small_model_args.edge_distance_in_proj = True
    on = build_model(small_model_args)

    d_off = off.encoder.edge_input_proj.weight.shape[1]
    d_on = on.encoder.edge_input_proj.weight.shape[1]
    assert d_on - d_off == 1
    assert d_on == small_model_args.num_edge_features


def test_encoder_norm_creates_layer_norms(small_model_args):
    from models import build_model

    small_model_args.encoder_norm = "layer"
    with_norm = build_model(small_model_args)
    small_model_args.encoder_norm = "none"
    without = build_model(small_model_args)

    n_with = sum("norm" in k for k in with_norm.state_dict())
    n_without = sum("norm" in k for k in without.state_dict())
    assert n_with > n_without


@pytest.mark.parametrize("flag", LOAD_CRITICAL)
def test_load_critical_flags_change_the_state_dict(small_model_args, flag):
    """Each of these alters the parameter set, which is why they must be passed
    explicitly at load time rather than left to a default."""
    from models import build_model

    base = set(build_model(small_model_args).state_dict())
    current = getattr(small_model_args, flag)
    setattr(small_model_args, flag,
            (not current) if isinstance(current, bool) else "none")
    other = set(build_model(small_model_args).state_dict())
    shapes_differ = base != other
    if not shapes_differ:
        # Same key set is acceptable only if a shape changed instead.
        setattr(small_model_args, flag, current)
        a = build_model(small_model_args).state_dict()
        setattr(small_model_args, flag,
                (not current) if isinstance(current, bool) else "none")
        b = build_model(small_model_args).state_dict()
        shapes_differ = any(a[k].shape != b[k].shape for k in a.keys() & b.keys())
    assert shapes_differ, f"{flag} had no effect on the model"


def test_masking_replaces_the_requested_fraction(torch, small_model_args):
    from models import build_model

    small_model_args.mask_rate = 0.5
    m = build_model(small_model_args)
    torch.manual_seed(0)
    x = torch.randn(100, small_model_args.num_features)
    out, (mask_nodes, keep_nodes) = m.encoding_mask_noise(x, mask_rate=0.5)
    assert len(mask_nodes) == 50
    assert len(keep_nodes) == 50
    assert len(set(mask_nodes.tolist()) & set(keep_nodes.tolist())) == 0
    assert not torch.equal(out[mask_nodes], x[mask_nodes]), "masked rows unchanged"
    assert torch.equal(out[keep_nodes], x[keep_nodes]), "kept rows were altered"


def test_forward_produces_a_finite_gradient(torch, small_model_args, synthetic_batch):
    """Training is impossible if the loss does not reach the parameters."""
    from models import build_model

    m = build_model(small_model_args)
    m.train()
    loss = m(synthetic_batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
