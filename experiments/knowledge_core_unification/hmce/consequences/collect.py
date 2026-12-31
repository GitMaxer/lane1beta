"""Small, disposable native Flat in exactly the geometry experiment's setup."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..input_geometry.collect import SEEDS, from_assets, receipt
from ..input_geometry.corpus import context_rows, records
from ..input_geometry.experiment import batch
from .panels import panels


def stimuli():
    data = panels(r["text"] for r in records() + context_rows())
    # Keep the tokenizer's word boundary even at the beginning of a short cue.
    return data, [{"text": " " + text} for column in data.values() for text in column]


def load(cache, seed):
    data, inputs = stimuli()
    old = records() + context_rows()

    def checked(filename, rows):
        with np.load(cache / filename, allow_pickle=False) as arrays:
            if arrays["seed"].item() != seed or arrays["receipt"].item() != receipt(
                rows
            ):
                raise ValueError(f"unrelated sensory observations in {filename}")
            cues = batch(arrays)
            if len(cues) != len(rows):
                raise ValueError("missing observations")
            return cues

    native = checked(f"effects-{seed}.npz", inputs)
    signals = {}
    i = 0
    for name, column in data.items():
        signals[name] = native[i : i + len(column)]
        i += len(column)
    return old, checked(f"{seed}.npz", old), signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.data.mkdir(parents=True, exist_ok=True)
    _, inputs = stimuli()
    for seed in SEEDS:
        path = args.data / f"effects-{seed}.npz"
        if path.exists():
            raise FileExistsError(path)
        arrays = from_assets(args.bpe, seed, inputs)
        np.savez(path, **arrays)
        print(seed, len(inputs), path.name)


if __name__ == "__main__":
    main()
