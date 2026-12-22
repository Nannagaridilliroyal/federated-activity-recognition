"""Write a tiny fake dataset in the State Farm folder layout, only for testing the code.

The images are coloured shapes. Results on them say nothing about real drivers.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make(root, drivers=8, per_class=12, size=(160, 120), seed=0):
    rng = np.random.default_rng(seed)
    root, rows = Path(root), []
    for d in range(drivers):
        tint = rng.integers(0, 60, 3)
        for c in range(10):
            folder = root / "imgs" / "train" / f"c{c}"
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(per_class + int(rng.integers(0, 4))):
                im = np.clip(rng.normal(70, 12, (size[1], size[0], 3)) + tint, 0, 255)
                x, y = 10 + (c % 5) * 28, 20 + (c // 5) * 50
                im[y:y + 25, x:x + 20] = 230
                name = f"img_{d}_{c}_{i}.jpg"
                Image.fromarray(im.astype(np.uint8)).save(folder / name)
                rows.append((f"p{d:03d}", f"c{c}", name))
    pd.DataFrame(rows, columns=["subject", "classname", "img"]).to_csv(
        root / "driver_imgs_list.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    make(p.parse_args().out)
