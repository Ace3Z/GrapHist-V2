# Checks against the actual released weights. Every test here skips cleanly when
# the checkpoint is absent, so the suite still passes on a fresh clone.
#
# Point at the weights with GRAPHIST_CHECKPOINT, or place graphist_v2.pt at the
# repository root.

import pytest

pytestmark = [pytest.mark.checkpoint, pytest.mark.fast]

EMBED_DIM = 512
ENCODER_PARAMS_M = 7.98  # millions, as reported for the released encoder


def _load(torch, model_args, path):
    from models import build_model

    model = build_model(model_args)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    return model, state


def test_checkpoint_uses_the_documented_key(torch, released_checkpoint):
    ckpt = torch.load(released_checkpoint, map_location="cpu", weights_only=False)
    assert "model_state_dict" in ckpt, (
        f"expected a model_state_dict entry, found {list(ckpt)[:8]}")


def test_released_weights_load_with_nothing_missing(torch, model_args, released_checkpoint):
    """Strict agreement between the shipped weights and the documented config."""
    model, state = _load(torch, model_args, released_checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing, f"missing keys: {list(missing)[:6]}"
    assert not unexpected, f"unexpected keys: {list(unexpected)[:6]}"


def test_encoder_size_matches_the_reported_figure(torch, model_args, released_checkpoint):
    model, state = _load(torch, model_args, released_checkpoint)
    model.load_state_dict(state, strict=False)
    n = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    assert n == pytest.approx(ENCODER_PARAMS_M, abs=0.05), (
        f"encoder is {n:.2f} M, expected about {ENCODER_PARAMS_M} M")


def test_wrong_architecture_is_rejected(torch, model_args, released_checkpoint):
    """The load-critical flags earn that name: with the wrong value the weights
    must not quietly fit. A test suite that only ever loads the right config
    would not notice the guard disappearing."""
    from models import build_model

    ckpt = torch.load(released_checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]

    model_args.concat_hidden = False
    wrong = build_model(model_args)
    # A size mismatch raises even with strict=False, so the rejection is loud
    # either way; accept a raise or a non-empty missing/unexpected report.
    rejected = False
    try:
        missing, unexpected = wrong.load_state_dict(state, strict=False)
        rejected = bool(missing or unexpected)
    except RuntimeError:
        rejected = True
    assert rejected, "the released weights loaded cleanly into the wrong architecture"


def test_embedding_is_finite_and_the_right_width(torch, model_args, released_checkpoint,
                                                 synthetic_batch):
    model, state = _load(torch, model_args, released_checkpoint)
    model.load_state_dict(state, strict=False)
    model.eval()
    b = synthetic_batch
    with torch.no_grad():
        out = model.embed(b.x, b.edge_index, b.edge_attr, b.batch)
    assert out.shape == (b.x.shape[0], EMBED_DIM)
    assert torch.isfinite(out).all()


def test_embedding_is_deterministic(torch, model_args, released_checkpoint, synthetic_batch):
    """Inference must not depend on hidden state; two calls have to agree exactly."""
    model, state = _load(torch, model_args, released_checkpoint)
    model.load_state_dict(state, strict=False)
    model.eval()
    b = synthetic_batch
    with torch.no_grad():
        a = model.embed(b.x, b.edge_index, b.edge_attr, b.batch)
        c = model.embed(b.x, b.edge_index, b.edge_attr, b.batch)
    assert torch.equal(a, c)


def test_representation_is_not_collapsed(torch, model_args, released_checkpoint):
    """The released model is the regularised one, so its projection should span
    many directions. A collapsed checkpoint concentrates nearly all the spectral
    mass in the first component."""
    model, state = _load(torch, model_args, released_checkpoint)
    model.load_state_dict(state, strict=False)
    w = model.encoder_to_decoder.weight.detach().float()
    s = torch.linalg.svdvals(w)
    first = float((s[0] ** 2) / s.pow(2).sum())
    assert first < 0.30, (
        f"first component holds {first:.3f} of the spectral mass, which is the "
        "signature of the collapsed checkpoint rather than the released one")
