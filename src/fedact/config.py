"""Every setting that affects a result lives here, and is saved with the run."""
from __future__ import annotations

from dataclasses import asdict, dataclass

CLASS_NAMES = [
    "safe driving", "texting (right)", "phone (right)", "texting (left)",
    "phone (left)", "operating radio", "drinking", "reaching behind",
    "hair and makeup", "talking to passenger",
]
NUM_CLASSES = len(CLASS_NAMES)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Config:
    # Data
    image_size: int = 128
    split_seed: int = 42          # fixes which drivers are train / val / test
    n_test_drivers: int = 5
    n_val_drivers: int = 3
    holdout_per_class: int = 8    # images per class kept back from each client
    # Unequal contribution: client sizes form a geometric series
    mean_client_size: int = 150
    min_client_size: int = 20
    # Training
    seeds: tuple = (0, 1, 2)
    rounds: int = 30
    local_epochs: int = 2
    batch_size: int = 32
    lr_cnn: float = 1e-3
    lr_transfer: float = 1e-4
    weight_decay: float = 1e-4
    prox_mu: float = 0.01
    # The tests switch this off because they run without internet access
    pretrained: bool = True
    num_workers: int = 4

    def to_dict(self) -> dict:
        return asdict(self)


def get_config(profile: str = "standard") -> Config:
    """`quick` checks that everything runs; `standard` gives the reported results."""
    if profile == "quick":
        return Config(seeds=(0,), rounds=5, local_epochs=1)
    if profile == "standard":
        return Config()
    raise ValueError(f"Unknown profile: {profile}")
