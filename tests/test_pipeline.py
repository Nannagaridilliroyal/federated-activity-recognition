"""Fast checks on a small synthetic dataset: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from fedact.config import NUM_CLASSES, Config  # noqa: E402
from fedact.data import (assign_sizes, geometric_sizes, load_metadata, make_clients,  # noqa: E402
                         split_client_holdout, split_drivers)
from fedact.experiment import run_all  # noqa: E402
from fedact.federated import average_states, client_weights  # noqa: E402
from fedact.models import build_model  # noqa: E402
from make_synthetic_data import make  # noqa: E402

CFG = Config(image_size=32, n_test_drivers=2, n_val_drivers=1, holdout_per_class=3,
             mean_client_size=40, min_client_size=20, seeds=(0,), rounds=2, local_epochs=1,
             pretrained=False)


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    make(path)
    return path


def test_no_leakage_and_equal_budget(root):
    df = load_metadata(root)
    split = split_drivers(df, CFG)
    assert not set(split["train"]) & set(split["test"] + split["val"])
    assert not set(split["val"]) & set(split["test"])
    pools, holdouts = split_client_holdout(df, split["train"], CFG)
    sizes = assign_sizes(pools, CFG, 0)
    assert sum(sizes["equal"].values()) == sum(sizes["unequal"].values())
    for scenario in sizes.values():
        for d, idx in make_clients(df, pools, scenario, 0).items():
            assert len(idx) == len(set(idx)) == scenario[d]
            assert not set(idx) & set(holdouts[d])
            assert set(df.loc[idx, "driver"]) == {d}


def test_default_sizes_are_unequal():
    sizes = geometric_sizes(18, 18 * 150, 20)
    assert sizes.sum() == 2700 and sizes[0] == 20 and sizes[-1] > 15 * sizes[0]


def test_weights_and_average():
    np.testing.assert_allclose(client_weights([1, 3], 1), [0.25, 0.75])
    np.testing.assert_allclose(client_weights([1, 3], 0), [0.5, 0.5])
    out = average_states([{"w": torch.tensor([0.0])}, {"w": torch.tensor([4.0])}], [0.25, 0.75])
    assert out["w"].item() == 3.0


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_model_shape(name):
    model = build_model(name, pretrained=False)
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, NUM_CLASSES)


def test_end_to_end(root, tmp_path):
    summary = run_all(root, tmp_path, cfg=CFG)
    assert len(summary) == 12
    for name in ["cnn", "resnet18"]:
        for f in [f"figures/confusion_matrix_{name}.png", f"figures/curves_{name}.png",
                  f"figures/roc_{name}.png", f"results/classification_report_{name}.csv",
                  f"checkpoints/{name}__unequal_fedavg.pt"]:
            assert (tmp_path / f).exists(), f
