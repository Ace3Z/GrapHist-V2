# VICReg is what separates the released model from the collapsed one, so these
# tests check the mechanism itself rather than only that training runs.
#
# The regulariser has two parts, both computed on the graph-level pooled
# embedding z of shape [G, D]:
#
#   variance   mean(relu(gamma - std(z, dim=0)))    keeps each dimension in use
#   covariance sum of squared off-diagonals / D     keeps dimensions decorrelated
#
# A dimension that carries no signal has std 0.01 (the 1e-4 inside the square
# root), so the variance hinge pays gamma - 0.01 for it. That is the term that
# opposes collapse.

import math

import pytest

pytestmark = pytest.mark.fast


def _model(small_model_args, var=0.0, cov=0.0, gamma=1.0):
    from models import build_model

    small_model_args.vicreg_var_weight = var
    small_model_args.vicreg_cov_weight = cov
    small_model_args.vicreg_gamma = gamma
    return build_model(small_model_args)


def _pooled(torch, n_graphs, dim, kind, gamma=1.0):
    """Build a representation with a known collapse profile.

    Returns (rep, batch) where rep is per-node and batch assigns one node per
    graph, so the pooled z equals rep exactly and the assertions stay exact.
    """
    batch = torch.arange(n_graphs)
    if kind == "collapsed":
        # Every graph maps to the same point: zero variance in every dimension.
        rep = torch.ones(n_graphs, dim)
    elif kind == "diverse":
        # Std comfortably above gamma in every dimension.
        rep = torch.randn(n_graphs, dim) * (gamma * 5)
    elif kind == "correlated":
        # One underlying factor copied across dimensions: high off-diagonal covariance.
        base = torch.randn(n_graphs, 1) * (gamma * 5)
        rep = base.repeat(1, dim)
    else:
        raise ValueError(kind)
    return rep, batch


def test_variance_term_is_near_gamma_when_collapsed(torch, small_model_args):
    """A fully collapsed batch should pay almost the whole hinge."""
    m = _model(small_model_args, var=0.05, gamma=1.0)
    rep, batch = _pooled(torch, 8, 16, "collapsed")
    _, comps = m._vicreg_terms(rep, batch)
    # std = sqrt(0 + 1e-4) = 0.01, so the hinge is gamma - 0.01.
    assert comps["vic_var"] == pytest.approx(1.0 - 0.01, abs=1e-6)


def test_variance_term_is_zero_when_dimensions_are_used(torch, small_model_args):
    """No penalty once every dimension carries variance above gamma."""
    torch.manual_seed(0)
    m = _model(small_model_args, var=0.05, gamma=1.0)
    rep, batch = _pooled(torch, 64, 16, "diverse", gamma=1.0)
    _, comps = m._vicreg_terms(rep, batch)
    assert comps["vic_var"] == pytest.approx(0.0, abs=1e-9)


def test_variance_term_scales_with_gamma(torch, small_model_args):
    """The hinge target is gamma, so raising it raises the penalty one-for-one."""
    rep, batch = _pooled(torch, 8, 16, "collapsed")
    for gamma in (0.5, 1.0, 2.0):
        m = _model(small_model_args, var=0.05, gamma=gamma)
        _, comps = m._vicreg_terms(rep, batch)
        assert comps["vic_var"] == pytest.approx(gamma - 0.01, abs=1e-6)


def test_covariance_term_penalises_correlated_dimensions(torch, small_model_args):
    """Duplicated dimensions are redundant capacity; the covariance term sees it."""
    torch.manual_seed(0)
    m = _model(small_model_args, cov=0.002)
    corr, batch = _pooled(torch, 64, 16, "correlated")
    indep, _ = _pooled(torch, 64, 16, "diverse")
    _, c_corr = m._vicreg_terms(corr, batch)
    _, c_indep = m._vicreg_terms(indep, batch)
    # Independent dimensions still show finite-sample covariance at 64 graphs,
    # so this asserts a wide separation rather than a near-zero baseline.
    assert c_corr["vic_cov"] > 10 * c_indep["vic_cov"], (
        f"correlated {c_corr['vic_cov']:.1f} vs independent {c_indep['vic_cov']:.1f}")


def test_covariance_term_needs_more_than_one_graph(torch, small_model_args):
    """Covariance is undefined for a single sample, so the term must not fire."""
    m = _model(small_model_args, cov=0.002)
    rep, batch = torch.ones(1, 16), torch.zeros(1, dtype=torch.long)
    _, comps = m._vicreg_terms(rep, batch)
    assert "vic_cov" not in comps


def test_gradient_pushes_a_collapsed_representation_apart(torch, small_model_args):
    """The decisive property: the variance term's gradient must undo collapse.

    A penalty that merely reports collapse would leave training unchanged. This
    takes one gradient step on the representation itself and checks the spread
    actually grows.
    """
    m = _model(small_model_args, var=1.0, gamma=1.0)
    torch.manual_seed(0)
    rep = (torch.ones(16, 8) + 0.001 * torch.randn(16, 8)).requires_grad_(True)
    batch = torch.arange(16)

    before = rep.std(dim=0).mean().item()
    reg, _ = m._vicreg_terms(rep, batch)
    reg.backward()
    assert rep.grad is not None and rep.grad.abs().sum() > 0, "no gradient reached rep"

    with torch.no_grad():
        stepped = rep - 10.0 * rep.grad  # descend the penalty
    after = stepped.std(dim=0).mean().item()
    assert after > before, f"spread did not increase: {before:.6f} -> {after:.6f}"


def test_weights_of_zero_disable_the_regulariser(torch, small_model_args, synthetic_batch):
    """The default configuration must be plain GraphMAE, with no hidden penalty."""
    m = _model(small_model_args, var=0.0, cov=0.0)
    m.train()
    m(synthetic_batch)
    assert "vic_var" not in m.last_loss_components
    assert "vic_cov" not in m.last_loss_components


def test_regulariser_is_reported_when_enabled(torch, small_model_args, synthetic_batch):
    m = _model(small_model_args, var=0.05, cov=0.002)
    m.train()
    loss = m(synthetic_batch)
    assert {"sce", "vic_var", "vic_cov"} <= set(m.last_loss_components)
    assert torch.isfinite(loss)


def test_regulariser_increases_the_training_loss(torch, small_model_args, synthetic_batch):
    """The penalty has to reach the number that is optimised, not just be logged."""
    torch.manual_seed(0)
    plain = _model(small_model_args, var=0.0, cov=0.0)
    plain.train()
    base = plain(synthetic_batch).item()

    torch.manual_seed(0)
    reg = _model(small_model_args, var=0.05, cov=0.002)
    reg.train()
    reg.load_state_dict(plain.state_dict())  # identical weights, only the loss differs
    withreg = reg(synthetic_batch).item()

    assert withreg > base, f"regularised loss {withreg} not above plain {base}"
    assert withreg - base == pytest.approx(
        0.05 * reg.last_loss_components["vic_var"]
        + 0.002 * reg.last_loss_components["vic_cov"],
        rel=1e-4,
    )


def test_regulariser_is_off_in_eval_mode(torch, small_model_args, synthetic_batch):
    """Validation loss must stay pure reconstruction, so the two stay comparable
    and the collapse metric measured on val is independent of the penalty."""
    m = _model(small_model_args, var=0.05, cov=0.002)
    m.eval()
    m(synthetic_batch)
    assert "vic_var" not in m.last_loss_components
    assert "vic_cov" not in m.last_loss_components


def test_released_weights_are_the_regularised_configuration():
    """The shipped defaults are the ones the released model was trained with."""
    import re
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = open(os.path.join(root, "src", "common", "cluster_env.sh")).read()
    # vicreg_full and the collapsed run share an architecture; only weights differ,
    # so the selector must not silently hand back the collapsed checkpoint.
    assert "vicreg_full" in env
    m = re.search(r'select_model\(\)\s*\{\s*local name="\$\{1:-\$\{MODEL:-([a-z_]+)\}\}"', env)
    assert m, "could not find the default model in select_model"
    assert m.group(1) == "vicreg_full"
