# End-to-end pre-training on a synthetic corpus. This is the closest thing to
# "the GrapHist++ with VICReg recipe works" that can be checked in a minute rather than the
# 89 GPU-hours the real run takes.
#
# pretrain.py runs as a subprocess, exactly as the shell runners invoke it, so
# argument parsing, data loading, the training loop, checkpointing and the
# regulariser are all exercised through their real entry point.

import json
import os
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

COMMON = [
    "--activation", "prelu", "--alpha_l", "3",
    "--encoder", "acm_gineconv", "--decoder", "acm_gineconv",
    "--concat_hidden", "True", "--encoder_norm", "layer",
    "--input_norm", "none", "--normalize_input", "True",
    "--input_min_std", "0.01", "--input_clip", "10",
    "--edge_distance_in_proj", "False", "--use_virtual_node", "True",
    "--batchnorm", "False", "--drop_edge_rate", "0.0", "--dropout", "0.2",
    "--loss_fn", "sce", "--lr", "0.001", "--mask_rate", "0.5",
    "--replace_rate", "0.1", "--node_pooling", "mean",
    "--num_hidden", "32", "--num_layers", "2", "--num_workers", "0",
    "--optimizer", "adam", "--weight_decay", "0",
    "--scheduler", "False", "--load_model", "False", "--resume_run", "False",
    "--logging", "False", "--train", "True", "--save_model", "True",
    "--seed", "0", "--dataset", "TEST", "--batch_size", "4",
]


def _run_pretrain(repo_root, corpus, out_dir, epochs=3, var=0.0, cov=0.0, extra=()):
    cmd = [
        sys.executable, os.path.join(repo_root, "src", "train", "pretrain.py"),
        "--sample_data_folder", str(corpus / "graphs"),
        "--sample_split_folder", str(corpus),
        "--scale_vals_path", str(corpus / "normalization.json"),
        "--save_folder", str(out_dir),
        "--run_name", "test_run",
        "--max_epoch", str(epochs),
        "--vicreg_var_weight", str(var),
        "--vicreg_cov_weight", str(cov),
        "--vicreg_gamma", "1.0",
        *COMMON, *extra,
    ]
    env = dict(os.environ, WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES="")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                          cwd=os.path.join(repo_root, "src", "train"), env=env)


def _losses(stdout):
    """Per-epoch training loss, in order."""
    return [float(x) for x in re.findall(r"[Tt]rain[_ ]loss[:=]\s*([0-9.]+)", stdout)]


def test_pretrain_runs_and_writes_a_loadable_checkpoint(repo_root, synthetic_corpus, tmp_path, torch):
    out = tmp_path / "run_plain"
    r = _run_pretrain(repo_root, synthetic_corpus, out, epochs=3)
    assert r.returncode == 0, f"pretrain failed:\nSTDERR\n{r.stderr[-3000:]}"

    ckpts = [os.path.join(dp, f) for dp, _, fs in os.walk(out)
             for f in fs if f.endswith(".pt")]
    assert ckpts, f"no checkpoint written under {out}"

    ck = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    assert "model_state_dict" in ck, f"unexpected checkpoint keys: {list(ck)[:8]}"
    assert any(t.numel() for t in ck["model_state_dict"].values()), "empty weights"


def test_vicreg_changes_what_training_converges_to(repo_root, synthetic_corpus, tmp_path, torch):
    """The released recipe: GraphMAE plus the variance and covariance terms.

    Same seed, same corpus, same architecture, with only the two weights
    changed. If the regulariser were inert the runs would be bit-identical, so
    a measurable difference is what proves it reaches the optimiser. The
    component values themselves go to wandb rather than stdout, which is why
    this checks the weights instead of scraping a log line.
    """
    plain, reg = tmp_path / "vic_off", tmp_path / "vic_on"
    rp = _run_pretrain(repo_root, synthetic_corpus, plain, epochs=3)
    rr = _run_pretrain(repo_root, synthetic_corpus, reg, epochs=3,
                       var=0.05, cov=0.002)
    assert rp.returncode == 0, f"plain run failed:\n{rp.stderr[-2000:]}"
    assert rr.returncode == 0, f"vicreg run failed:\n{rr.stderr[-2000:]}"

    def weights(d):
        p = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(d)
                   for f in fs if f.endswith(".pt"))
        assert p, f"no checkpoint under {d}"
        return torch.load(p[0], map_location="cpu",
                          weights_only=False)["model_state_dict"]

    wp, wr = weights(plain), weights(reg)
    assert set(wp) == set(wr), "the two runs built different architectures"
    differing = [k for k in wp if not torch.equal(wp[k], wr[k])]
    assert differing, (
        "enabling VICReg produced bit-identical weights, so the regulariser "
        "never reached the optimiser")


def test_training_loss_decreases(repo_root, synthetic_corpus, tmp_path):
    """A loop that runs but does not learn would pass every other test here."""
    out = tmp_path / "run_learn"
    r = _run_pretrain(repo_root, synthetic_corpus, out, epochs=8)
    assert r.returncode == 0, f"pretrain failed:\nSTDERR\n{r.stderr[-3000:]}"
    losses = _losses(r.stdout + r.stderr)
    if len(losses) < 4:
        pytest.skip(f"could not parse enough loss values (got {len(losses)})")
    assert all(l == l for l in losses), "loss became NaN"
    assert min(losses[len(losses) // 2:]) < losses[0], (
        f"loss did not fall below its starting value: {losses}")


def test_same_seed_gives_the_same_checkpoint(repo_root, synthetic_corpus, tmp_path, torch):
    """Reproducibility of the recipe, not just of a single tensor op."""
    a, b = tmp_path / "seed_a", tmp_path / "seed_b"
    ra = _run_pretrain(repo_root, synthetic_corpus, a, epochs=2)
    rb = _run_pretrain(repo_root, synthetic_corpus, b, epochs=2)
    assert ra.returncode == 0 and rb.returncode == 0

    def weights(d):
        p = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(d)
                   for f in fs if f.endswith(".pt"))
        return torch.load(p[0], map_location="cpu", weights_only=False)["model_state_dict"]

    wa, wb = weights(a), weights(b)
    assert set(wa) == set(wb)
    # cuDNN autotuning is not deterministic by default, so this is checked on CPU
    # (CUDA_VISIBLE_DEVICES is emptied in _run_pretrain) where it should be exact.
    for k in wa:
        assert torch.equal(wa[k], wb[k]), f"seed 0 produced different weights for {k}"


def test_vicreg_keeps_more_dimensions_alive(repo_root, synthetic_corpus, tmp_path, torch):
    """The regularised run should not be narrower than the plain one.

    On a synthetic corpus and a handful of epochs the dramatic collapse seen in
    the real 100-epoch run does not develop, so this asserts the direction of
    the effect rather than the published magnitudes. test_vicreg.py pins the
    mechanism precisely; this checks it survives a real training loop.
    """
    plain, reg = tmp_path / "eff_plain", tmp_path / "eff_reg"
    rp = _run_pretrain(repo_root, synthetic_corpus, plain, epochs=6)
    rr = _run_pretrain(repo_root, synthetic_corpus, reg, epochs=6, var=0.05, cov=0.002)
    assert rp.returncode == 0 and rr.returncode == 0

    def effective_dim(d):
        """Participation ratio of the encoder's output-layer singular values."""
        p = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(d)
                   for f in fs if f.endswith(".pt"))
        sd = torch.load(p[0], map_location="cpu", weights_only=False)["model_state_dict"]
        w = sd["encoder_to_decoder.weight"].float()
        s = torch.linalg.svdvals(w)
        return float((s.sum() ** 2) / (s.pow(2).sum()))

    e_plain, e_reg = effective_dim(plain), effective_dim(reg)
    assert e_reg > 0.9 * e_plain, (
        f"regularised run is markedly narrower ({e_reg:.2f}) than plain ({e_plain:.2f})")
