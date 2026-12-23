# Repository-level invariants: every module imports, every shell runner parses,
# and nothing is pinned to one machine. These catch the breakage a refactor
# causes without needing any data at all.

import ast
import os
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.fast

# Absolute locations that would tie the tree to one machine. Matches are allowed
# only inside a warned fallback, which is how every real path is expressed.
MACHINE_PATHS = re.compile(
    r"/home/|/mnt/|/Users/|/scratch/|/nfs/|/cluster/|C:\\\\|PATH/TO"
)
ALLOWED = re.compile(
    r"default_path|_DATA_HOME_DEFAULT|falling back|_env_path\(|expanduser"
    r"|_require_path|\$\{?HOME|cluster_env\.sh|^\s*#"
)


def _tracked(repo_root, *suffixes):
    out = subprocess.run(["git", "ls-files"], cwd=repo_root,
                         capture_output=True, text=True).stdout.split()
    return [f for f in out if f.endswith(suffixes)]


def test_every_python_file_parses(repo_root):
    bad = []
    for f in _tracked(repo_root, ".py"):
        try:
            ast.parse(open(os.path.join(repo_root, f)).read())
        except SyntaxError as e:
            bad.append(f"{f}: {e}")
    assert not bad, "syntax errors:\n" + "\n".join(bad)


def test_every_shell_script_parses(repo_root):
    bad = []
    for f in _tracked(repo_root, ".sh"):
        r = subprocess.run(["bash", "-n", os.path.join(repo_root, f)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f"{f}: {r.stderr.strip()}")
    assert not bad, "shell syntax errors:\n" + "\n".join(bad)


def test_no_machine_specific_paths(repo_root):
    """Any absolute location must sit behind a documented, warned fallback."""
    offenders = []
    for f in _tracked(repo_root, ".py", ".sh", ".yaml", ".yml", ".txt", ".md"):
        # The suite itself names these paths in order to search for them.
        if f.startswith("tests/"):
            continue
        for i, line in enumerate(open(os.path.join(repo_root, f),
                                      errors="ignore"), 1):
            if MACHINE_PATHS.search(line) and not ALLOWED.search(line):
                offenders.append(f"{f}:{i}: {line.strip()[:90]}")
    assert not offenders, "hardcoded paths:\n" + "\n".join(offenders)


def test_no_module_docstring_headers(repo_root):
    """Files open with a short comment header, not a triple-quoted block."""
    offenders = []
    for f in _tracked(repo_root, ".py"):
        src = open(os.path.join(repo_root, f)).read()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        if ast.get_docstring(tree):
            offenders.append(f)
    assert not offenders, f"module docstrings present in: {offenders}"


def test_no_unresolved_todo_markers(repo_root):
    offenders = []
    for f in _tracked(repo_root, ".py", ".sh"):
        for i, line in enumerate(open(os.path.join(repo_root, f),
                                      errors="ignore"), 1):
            if re.search(r"#\s*(TODO|FIXME|XXX|HACK)\b", line):
                offenders.append(f"{f}:{i}")
    assert not offenders, f"unresolved markers: {offenders}"


def _first_party_importable(repo_root, rel):
    """Import a module the way its own directory would see it.

    A trailing slash means a package, which is imported by name from its
    parent rather than as a loose file.
    """
    if rel.endswith("/"):
        d = os.path.join(repo_root, os.path.dirname(rel.rstrip("/")))
        name = os.path.basename(rel.rstrip("/"))
    else:
        d = os.path.join(repo_root, os.path.dirname(rel))
        name = os.path.basename(rel)[:-3]
    r = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {d!r}); import importlib; "
         f"importlib.import_module({name!r})"],
        capture_output=True, text=True, timeout=180,
    )
    return r.returncode, r.stderr


@pytest.mark.parametrize("module", [
    "src/train/models/",
    "src/train/utils.py",
    "src/train/pretrain.py",
    "src/train/generate_embs.py",
    "src/evaluate/main_slide.py",
    "studies/homophily/homophily_metrics.py",
    "studies/survival/investigate.py",
])
def test_key_modules_import(repo_root, module):
    """These are the entry points every experiment funnels through."""
    if not os.path.exists(os.path.join(repo_root, module)):
        pytest.skip(f"{module} not present")
    rc, err = _first_party_importable(repo_root, module)
    assert rc == 0, f"{module} failed to import:\n{err[-1500:]}"


def test_env_yaml_pins_a_cuda_torch(repo_root):
    """The RTX 50 series needs sm_120, which arrived with the CUDA 12.8 wheels."""
    env = open(os.path.join(repo_root, "env.yaml")).read()
    m = re.search(r"torch==([0-9.]+)\+cu(\d+)", env)
    assert m, "no pinned CUDA torch in env.yaml"
    assert int(m.group(2)) >= 128, f"cu{m.group(2)} predates sm_120 support"
