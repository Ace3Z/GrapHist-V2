# The experiment runners, checked without running any experiment. DRY_RUN makes
# each one resolve every path and print the commands it would execute, so the
# wiring can be verified on a machine that holds none of the data.

import os
import re
import subprocess

import pytest

pytestmark = pytest.mark.fast

RUNNERS = [
    "run_adaptergnn.sh",
    "run_batch_effects.sh",
    "run_edge_updates.sh",
    "run_homophily.sh",
    "run_preprocessing_runtime.sh",
    "run_survival.sh",
]


def _dry_run(repo_root, script, extra_env=None):
    env = dict(os.environ, DRY_RUN="1",
               RESULTS_ROOT=str(repo_root), OUT_ROOT="/tmp/graphist_test_out")
    env.update(extra_env or {})
    return subprocess.run(
        ["bash", os.path.join(repo_root, "experiments", script)],
        capture_output=True, text=True, env=env, timeout=180,
    )


def test_all_runners_are_present(repo_root):
    missing = [s for s in RUNNERS
               if not os.path.isfile(os.path.join(repo_root, "experiments", s))]
    assert not missing, f"missing runners: {missing}"


@pytest.mark.parametrize("script", RUNNERS)
def test_runner_reports_missing_inputs_instead_of_proceeding(repo_root, script):
    """Pointed at a directory with no bundles, each runner must stop with a
    message naming what it wanted, rather than producing an empty result."""
    r = _dry_run(repo_root, script)
    out = r.stdout + r.stderr
    if r.returncode == 0:
        # It found everything it needed, which is fine on a machine that has the
        # data. It must then have printed the commands it would run.
        assert ">>>" in out, f"{script} exited 0 without resolving any step"
    else:
        assert "[ERROR]" in out, (
            f"{script} failed without saying why:\n{out[-800:]}")


@pytest.mark.parametrize("script", RUNNERS)
def test_runner_never_writes_into_the_results_bundles(repo_root, script):
    """A rerun must not be able to overwrite a published number."""
    src = open(os.path.join(repo_root, "experiments", script)).read()
    for m in re.finditer(r'(OUT|OUTPUT_DIR|SAVE_DIR)="([^"]*)"', src):
        assert "RESULTS_ROOT" not in m.group(2), (
            f"{script} writes into RESULTS_ROOT via {m.group(0)}")


def test_dry_run_executes_nothing(repo_root, tmp_path):
    """DRY_RUN has to be honoured, or 'just checking' would launch real work.

    Driven through run() directly rather than a runner, because a runner stops
    at its first missing input long before reaching a step, and this needs to
    observe what happens when a step *is* reached.
    """
    marker = tmp_path / "side_effect"
    script = (
        f'REPO_ROOT="{repo_root}"\n'
        f'source "{repo_root}/experiments/common.sh"\n'
        'DRY_RUN=1\n'
        f'run "would-touch-a-file" touch "{marker}"\n'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       timeout=120)
    out = r.stdout + r.stderr
    assert "[DRY_RUN] not executed" in out, out[-500:]
    assert not marker.exists(), "DRY_RUN still ran the command"


def test_common_helper_reports_a_failed_step(repo_root):
    """run() must propagate a non-zero status; a silent failure would let a
    broken pipeline print its closing banner as though it had worked."""
    script = (
        f'REPO_ROOT="{repo_root}"\n'
        f'source "{repo_root}/experiments/common.sh"\n'
        'DRY_RUN=0\n'
        'if run "deliberate-failure" false; then echo VERDICT=swallowed; '
        'else echo "VERDICT=propagated:$?"; fi\n'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       timeout=120)
    out = r.stdout + r.stderr
    assert "VERDICT=propagated:1" in out, f"run() swallowed a failure:\n{out[-600:]}"
    assert "[ERROR] step failed" in out


def test_pretraining_is_guarded(repo_root, tmp_path):
    """89 GPU-hours should not start by accident.

    The runner refuses to start before it finds a bundle, so pointing RESULTS_ROOT at
    a directory without one never reaches the guard. A stub bundle is enough: only the
    checkpoint's existence is checked before STAGE dispatches.
    """
    bundle = tmp_path / "edge_updates" / "FINAL_v2reg_vicreg_full"
    bundle.mkdir(parents=True)
    (bundle / "graphist_V2.pt").touch()
    env = dict(os.environ, STAGE="pretrain", DRY_RUN="1",
               RESULTS_ROOT=str(tmp_path), OUT_ROOT=str(tmp_path / "out"))
    r = subprocess.run(
        ["bash", os.path.join(repo_root, "experiments", "run_edge_updates.sh")],
        capture_output=True, text=True, env=env, timeout=180)
    out = r.stdout + r.stderr
    assert "[ABORT]" in out and "CONFIRM_PRETRAIN" in out, out[-800:]
    assert r.returncode != 0


def test_unknown_model_name_is_rejected(repo_root):
    """An unrecognised MODEL must fail rather than fall back to some default,
    since the wrong checkpoint yields quietly wrong numbers."""
    script = (
        f'REPO_ROOT="{repo_root}"\n'
        f'source "{repo_root}/src/common/cluster_env.sh"\n'
        'STUDENT_ROOT=/tmp\n'
        'if select_model typo_not_a_model 2>/dev/null; then echo VERDICT=accepted; '
        'else echo VERDICT=rejected; fi\n'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       timeout=120)
    assert "VERDICT=rejected" in (r.stdout + r.stderr)


@pytest.mark.parametrize("name,ckpt_dir,arch", [
    ("vicreg_full",       "gineconv_vicreg_full",              ("layer", "0.01", "10", "False")),
    ("ln_minstd_distw",   "gineconv_pretrain_ln_minstd_distw", ("layer", "0.01", "10", "False")),
    ("gineconv_pretrain", "gineconv_pretrain",                 ("none", "0.0", "0.0", "True")),
])
def test_each_model_maps_to_its_own_checkpoint(repo_root, name, ckpt_dir, arch):
    """Every name must resolve to its own weights and its own architecture.

    Two of the three share an architecture and differ only in weights, so a
    mapping that quietly returned the wrong checkpoint would still load and
    still run, and would simply produce another model's numbers.
    """
    script = (
        f'REPO_ROOT="{repo_root}"\n'
        f'source "{repo_root}/src/common/cluster_env.sh"\n'
        'STUDENT_ROOT=/S\n'
        f'select_model {name} >/dev/null 2>&1\n'
        'echo "CKPT=$CHECKPOINT|NORM=$ENCODER_NORM|MINSTD=$INPUT_MIN_STD'
        '|CLIP=$INPUT_CLIP|PROJ=$EDGE_DISTANCE_IN_PROJ|TAG=$EMB_TAG"\n'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       timeout=120)
    out = r.stdout.strip()
    norm, minstd, clip, proj = arch
    assert f"/S/checkpoints/{ckpt_dir}/{ckpt_dir}_checkpoint.pt" in out, out
    assert f"NORM={norm}|" in out, out
    assert f"MINSTD={minstd}|" in out, out
    assert f"CLIP={clip}|" in out, out
    assert f"PROJ={proj}|" in out, out
    assert f"TAG={name}" in out, out


def test_model_selector_pairs_checkpoint_with_architecture(repo_root):
    """Selecting a model must set its architecture too; the two drifting apart
    is what silently produced embeddings from the wrong encoder."""
    script = (
        f'REPO_ROOT="{repo_root}"\n'
        f'source "{repo_root}/src/common/cluster_env.sh"\n'
        'STUDENT_ROOT=/S\n'
        'select_model vicreg_full >/dev/null 2>&1\n'
        'echo "CKPT=$CHECKPOINT NORM=$ENCODER_NORM CLIP=$INPUT_CLIP '
        'MINSTD=$INPUT_MIN_STD PROJ=$EDGE_DISTANCE_IN_PROJ"\n'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       timeout=120)
    out = r.stdout
    assert "gineconv_vicreg_full" in out
    assert "NORM=layer" in out
    assert "CLIP=10" in out
    assert "MINSTD=0.01" in out
    assert "PROJ=False" in out
