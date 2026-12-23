# Tests

Verify the pipeline without running any of it. The default tier needs no data,
no GPU and no checkpoint, and finishes in about fifteen seconds.

```bash
conda env create -f env.yaml && conda activate graphist
bash tests/run_tests.sh            # fast tier
bash tests/run_tests.sh slow       # only the pre-training tests (real training, synthetic data)
bash tests/run_tests.sh all        # everything available here
```

Anything whose prerequisites are missing skips rather than fails, so a fresh
clone with no data reports green. To include the checks against the released
weights, point at them:

```bash
GRAPHIST_CHECKPOINT=/path/to/graphist_v2.pt bash tests/run_tests.sh
```

## What each file covers

| File | Question it answers |
|---|---|
| `test_structure.py` | Does everything parse and import, with no path tied to one machine? |
| `test_model.py` | Is the architecture the one the released weights need? |
| `test_vicreg.py` | Does the anti-collapse regulariser actually work? |
| `test_pretrain.py` | Does the pre-training entry point train end to end, with and without VICReg? |
| `test_experiment_scripts.py` | Do the runners resolve, guard and fail correctly? |
| `test_released_checkpoint.py` | Do the shipped weights load and behave? |

## The VICReg tests

These are the ones worth reading. VICReg is the difference between the released
model and the collapsed one, so the suite pins the mechanism rather than
settling for "training ran".

The regulariser has two parts, both on the graph-level pooled embedding `z`:

```
variance    mean(relu(gamma - std(z, dim=0)))   an unused dimension has std 0.01
                                                (the square root of the epsilon), so it costs gamma - 0.01
covariance  sum of squared off-diagonals / D    redundant dimensions cost extra
```

What is checked, and why each matters:

- **A collapsed batch pays `gamma - 0.01`.** Exact, not approximate: with zero
  variance the epsilon inside the square root fixes std at 0.01.
- **A well-spread batch pays nothing.** The hinge must switch off once every
  dimension is in use, or it would fight the reconstruction objective forever.
- **The gradient pulls a collapsed representation apart.** A penalty that only
  reported collapse would leave training unchanged, so one step is taken on the
  representation and the spread is measured before and after.
- **The penalty reaches the optimised loss**, and by exactly
  `var_weight * vic_var + cov_weight * vic_cov`.
- **It is inactive in eval mode**, which keeps validation loss pure
  reconstruction so the collapse metric measured there stays independent of it.
- **Training with it converges somewhere else.** Same seed, same corpus, only
  the weights changed: bit-identical results would mean the term never reached
  the optimiser. This one trains for real, so it runs in the slow tier
  (`test_pretrain.py`).

## Pre-training

`test_pretrain.py` runs `src/train/pretrain.py` as a subprocess against a
synthetic corpus generated to the real data contract, so argument parsing,
loading, the training loop and checkpointing are exercised through the same
entry point the shell runners use. It checks the run completes, the checkpoint
reloads, the loss falls, and the same seed reproduces the same weights, all with
VICReg off on a narrow model (width 32, two layers). Two more runs turn VICReg on and
check that the weights change and that the representation is not markedly narrower.

The corpus is synthetic and the runs are a few epochs, so this does not
reproduce the dimensional collapse seen in the real hundred-epoch run. The
magnitudes reported in the [main README](../README.md) come from the full 100-epoch runs,
with and without VICReg; these tests pin the mechanism and
the plumbing.

## Adding a test

Mark it with the tier it belongs to, and skip rather than fail when something
external is missing:

```python
@pytest.mark.fast
def test_something(model_args):
    ...

def test_needs_weights(released_checkpoint):   # skips if absent
    ...
```

Fixtures live in `conftest.py`: `synthetic_batch` for a batched set of graphs,
`synthetic_corpus` for a full on-disk dataset, `model_args` for the released
configuration and `small_model_args` for a narrow one that trains in seconds.
