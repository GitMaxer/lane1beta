"""Obtain read-only 64D sensor tables from the previous pinned CPU setup."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np


def scenes():
    # Keep one shared leading event so that even a total reset is observable.
    return [
        {
            "text": "items:"
            + "".join(
                (" " + word) * n
                for word, n in zip(
                    ("red", "green", "blue", "gold"), levels, strict=True
                )
            )
        }
        for levels in product(range(4), repeat=4)
    ]


def main():
    from ..consequences.geometry import scene
    from ..input_geometry.collect import SEEDS, from_assets, receipt
    from ..input_geometry.experiment import batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    items = scenes()
    for seed in SEEDS:
        path = args.out / f"causal-{seed}.npz"
        data = from_assets(args.bpe, seed, items)
        if data["receipt"] != receipt(items):
            raise ValueError("unrelated inputs")
        with path.open("xb") as f:
            np.savez(
                f,
                seed=seed,
                receipt=data["receipt"],
                pooled=data["pooled"],
                events=scene(batch(data)),
            )
        print(seed, len(items), path.name)


if __name__ == "__main__":
    main()
