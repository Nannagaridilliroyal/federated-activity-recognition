"""Dataset loading, preprocessing, driver-level splits and client construction."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, Config


def find_data_root(start: str | Path) -> Path:
    """Return the folder that holds driver_imgs_list.csv and imgs/train."""
    start = Path(start)
    # Only look a few levels down: a full search would walk 100,000 images.
    for pattern in ("", "*/", "*/*/", "*/*/*/"):
        for csv in sorted(start.glob(pattern + "driver_imgs_list.csv")):
            if (csv.parent / "imgs" / "train").is_dir():
                return csv.parent
    raise FileNotFoundError(
        f"No driver_imgs_list.csv next to imgs/train under {start}. See data/README.md."
    )


def load_metadata(root: str | Path) -> pd.DataFrame:
    """One row per labelled image: driver, label (0-9) and file path."""
    root = Path(root)
    df = pd.read_csv(root / "driver_imgs_list.csv")
    df = df.rename(columns={"subject": "driver"})
    df["label"] = df["classname"].str[1:].astype(int)
    df["path"] = [str(root / "imgs" / "train" / c / i) for c, i in zip(df["classname"], df["img"])]
    return df[["driver", "label", "path"]].reset_index(drop=True)


def load_images(paths: list[str], size: int, workers: int = 4) -> torch.Tensor:
    """Decode and resize images once, and keep them in memory as uint8 (N, 3, H, W)."""
    out = np.empty((len(paths), 3, size, size), dtype=np.uint8)

    def read(i: int) -> None:
        with Image.open(paths[i]) as im:
            im.draft("RGB", (size * 2, size * 2))  # faster JPEG decoding
            im = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            out[i] = np.asarray(im).transpose(2, 0, 1)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(read, range(len(paths))))
    return torch.from_numpy(out)


def normalise(batch: torch.Tensor) -> torch.Tensor:
    """uint8 images to floats normalised with the ImageNet mean and std."""
    mean = torch.tensor(IMAGENET_MEAN, device=batch.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=batch.device).view(1, 3, 1, 1)
    return (batch.float() / 255.0 - mean) / std


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Random rotation, zoom, shift, brightness and contrast on a uint8 batch.

    There is deliberately no horizontal flip: it would turn "texting (right)"
    into "texting (left)" and make the label wrong.
    """
    n, dev = batch.shape[0], batch.device
    x = batch.float()
    angle = (torch.rand(n, device=dev) * 2 - 1) * (10 * np.pi / 180)
    scale = 1 + (torch.rand(n, device=dev) * 2 - 1) * 0.1
    shift = (torch.rand(n, 2, device=dev) * 2 - 1) * 0.1
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([
        torch.stack([cos, -sin, shift[:, 0]], 1),
        torch.stack([sin, cos, shift[:, 1]], 1),
    ], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    bright = 1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * 0.2
    contrast = 1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * 0.2
    mean = x.mean((1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean * bright).clamp(0, 255)


def split_drivers(df: pd.DataFrame, cfg: Config) -> dict[str, list[str]]:
    """Put whole drivers in train, validation or test.

    Images are video frames, so frames of one driver look almost the same. A
    random split by image would leak near-copies into the test set.
    """
    drivers = sorted(df["driver"].unique())
    order = np.random.default_rng(cfg.split_seed).permutation(len(drivers))
    shuffled = [drivers[i] for i in order]
    a, b = cfg.n_test_drivers, cfg.n_test_drivers + cfg.n_val_drivers
    return {
        "test": sorted(shuffled[:a]),
        "val": sorted(shuffled[a:b]),
        "train": sorted(shuffled[b:]),
    }


def split_client_holdout(df: pd.DataFrame, drivers: list[str], cfg: Config):
    """For each client, keep a small class-balanced holdout; the rest is its pool."""
    rng = np.random.default_rng(cfg.split_seed + 1)
    pools: dict[str, np.ndarray] = {}
    holdouts: dict[str, np.ndarray] = {}
    for driver in drivers:
        rows = df[df["driver"] == driver]
        hold, pool = [], []
        for label in range(NUM_CLASSES):
            idx = rng.permutation(rows.index[rows["label"] == label].to_numpy())
            k = min(cfg.holdout_per_class, len(idx) // 3)
            hold.extend(idx[:k])
            pool.extend(idx[k:])
        holdouts[driver] = np.array(sorted(hold), dtype=int)
        pools[driver] = np.array(sorted(pool), dtype=int)
    return pools, holdouts


def geometric_sizes(n_clients: int, total: int, smallest: int) -> np.ndarray:
    """Sizes growing by a constant ratio from `smallest`, adding up to `total`."""
    if total < n_clients * smallest:
        raise ValueError("total is too small for this many clients")
    low, high = 1.0, 10.0
    for _ in range(100):  # bisection on the ratio
        mid = (low + high) / 2
        if smallest * np.sum(mid ** np.arange(n_clients)) < total:
            low = mid
        else:
            high = mid
    sizes = np.floor(smallest * low ** np.arange(n_clients)).astype(int)
    sizes[-1] += total - sizes.sum()
    return sizes


def assign_sizes(pools: dict[str, np.ndarray], cfg: Config, seed: int) -> dict[str, dict[str, int]]:
    """Client sizes for both scenarios, with the same total number of images."""
    drivers = sorted(pools)
    n = len(drivers)
    total = n * cfg.mean_client_size
    capacity = np.array([len(pools[d]) for d in drivers])
    if capacity.min() < cfg.mean_client_size:
        raise ValueError("mean_client_size is larger than the smallest client's pool")
    sizes = geometric_sizes(n, total, cfg.min_client_size)
    rng = np.random.default_rng(1000 + seed)
    # Which driver is "data poor" is random per seed, as long as each has enough images.
    for _ in range(100_000):
        perm = rng.permutation(sizes)
        if np.all(perm <= capacity):
            break
    else:
        raise ValueError("No driver has enough images for the largest client size")
    return {
        "equal": {d: cfg.mean_client_size for d in drivers},
        "unequal": {d: int(s) for d, s in zip(drivers, perm)},
    }


def sample_client(pool: np.ndarray, labels: np.ndarray, size: int, rng) -> np.ndarray:
    """Pick `size` images from a pool, as evenly over the classes as possible.

    Equal class shares keep the amount of data as the only thing that differs
    between clients.
    """
    queues = [list(rng.permutation(pool[labels[pool] == c])) for c in range(NUM_CLASSES)]
    chosen: list[int] = []
    while len(chosen) < size:
        if not any(queues):
            raise ValueError("pool is smaller than the requested size")
        for c in rng.permutation(NUM_CLASSES):
            if queues[c] and len(chosen) < size:
                chosen.append(int(queues[c].pop()))
    return np.array(chosen, dtype=int)


def make_clients(df, pools, sizes: dict[str, int], seed: int) -> dict[str, np.ndarray]:
    """Image indices held by each client."""
    labels = df["label"].to_numpy()
    return {
        d: sample_client(pools[d], labels, sizes[d], np.random.default_rng([seed, i]))
        for i, d in enumerate(sorted(pools))
    }
