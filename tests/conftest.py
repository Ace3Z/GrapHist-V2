# Shared fixtures. The synthetic corpus below mirrors the real data contract
# exactly (column names, tensor shapes, dtypes), so a test that passes here
# exercises the same code path a real run does.

import json
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_TRAIN = os.path.join(REPO_ROOT, "src", "train")

# Scripts are launched from their own directory, so tests import them the same way.
for p in (SRC_TRAIN, os.path.join(REPO_ROOT, "src", "evaluate")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Real dimensions. Hardcoding them is deliberate: if the feature pipeline ever
# changes width, the released weights stop loading, and a test that silently
# adapted would hide exactly the breakage worth catching.
NUM_NODE_FEATURES = 96
NUM_EDGE_FEATURES = 75
EMBED_DIM = 512


def pytest_configure(config):
    for marker, blurb in [
        ("fast", "no data, no GPU, seconds"),
        ("slow", "trains or embeds for real; a minute or two"),
        ("checkpoint", "needs the released checkpoint"),
        ("data", "needs the result bundles"),
    ]:
        config.addinivalue_line("markers", f"{marker}: {blurb}")


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT


@pytest.fixture(scope="session")
def torch():
    return pytest.importorskip("torch")


@pytest.fixture(scope="session")
def released_checkpoint():
    """Path to the released weights, or skip. Set GRAPHIST_CHECKPOINT to point at them."""
    env = os.environ.get("GRAPHIST_CHECKPOINT")
    candidates = [env] if env else []
    candidates += [
        os.path.expanduser(
            "~/uni/mp_final_results/edge_updates/FINAL_v2reg_vicreg_full/graphist_V2.pt"
        ),
        os.path.join(REPO_ROOT, "graphist_v2.pt"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    pytest.skip("no released checkpoint; set GRAPHIST_CHECKPOINT to run this")


@pytest.fixture
def model_args():
    """The released model's configuration, as build_model consumes it."""

    class Args:
        encoder = decoder = "acm_gineconv"
        num_features = NUM_NODE_FEATURES
        num_edge_features = NUM_EDGE_FEATURES
        num_hidden = EMBED_DIM
        num_layers = 5
        concat_hidden = True
        encoder_norm = "layer"
        input_norm = "none"
        edge_distance_in_proj = False
        batchnorm = False
        activation = "prelu"
        loss_fn = "sce"
        alpha_l = 3
        mask_rate = 0.5
        replace_rate = 0.1
        drop_edge_rate = 0.0
        vicreg_var_weight = 0.0
        vicreg_cov_weight = 0.0
        vicreg_gamma = 1.0

    return Args


@pytest.fixture
def small_model_args(model_args):
    """Same architecture, narrow enough to build and train in seconds."""
    model_args.num_hidden = 32
    model_args.num_layers = 2
    return model_args


def _make_graph(torch, n_nodes, seed):
    """One PyG graph with the real feature widths and a connected edge set."""
    from torch_geometric.data import Data

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_nodes, NUM_NODE_FEATURES, generator=gen)
    # A ring guarantees every node has degree >= 2, so no node is isolated and
    # the degree normalisation in the encoder never divides by zero.
    src = torch.arange(n_nodes)
    dst = (src + 1) % n_nodes
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    edge_attr = torch.rand(edge_index.size(1), NUM_EDGE_FEATURES, generator=gen)
    # Column 0 is the spatial distance in micrometres, not a z-scored feature.
    edge_attr[:, 0] = torch.rand(edge_index.size(1), generator=gen) * 100
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


@pytest.fixture
def synthetic_batch(torch):
    """A batched set of graphs, shaped like what the DataLoader yields."""
    from torch_geometric.data import Batch

    graphs = [_make_graph(torch, n_nodes=12 + i, seed=100 + i) for i in range(4)]
    return Batch.from_data_list(graphs)


@pytest.fixture
def synthetic_corpus(torch, tmp_path):
    """A complete on-disk dataset: graphs plus the three files training reads.

    Returns the directory. Layout and column names match the real corpus, so
    pretrain.py runs against this without special-casing.
    """
    import pandas as pd

    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()

    rows, splits = [], []
    n_graphs = 16
    for i in range(n_graphs):
        g = _make_graph(torch, n_nodes=10 + (i % 5), seed=i)
        sample_id = f"sample_{i:03d}"
        path = graph_dir / f"{sample_id}.pt"
        torch.save(g, path)
        rows.append({"sample_id": sample_id, "graph_path": str(path)})
        # Enough val graphs for the collapse metric to have something to pool.
        splits.append({"sample_id": sample_id, "split": "train" if i < 12 else "val"})

    pd.DataFrame(rows).to_csv(graph_dir / "sample_labels_rich.csv", index=False)
    pd.DataFrame(splits).to_csv(tmp_path / "sample_split.csv", index=False)

    # Standardisation statistics, one entry per feature column.
    norm = {
        "x": {"mean": [0.0] * NUM_NODE_FEATURES, "std": [1.0] * NUM_NODE_FEATURES},
        "edge_attr": {
            "mean": [50.0] + [0.5] * (NUM_EDGE_FEATURES - 1),
            "std": [25.0] + [0.3] * (NUM_EDGE_FEATURES - 1),
        },
    }
    (tmp_path / "normalization.json").write_text(json.dumps(norm))

    return tmp_path
