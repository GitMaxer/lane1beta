"""Collect native CPU observations once. No model fitting, physical ticks or HKB."""

import argparse
import random
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .corpus import concepts, context_rows, records, source
from .sensory import observe

SEEDS = (8311, 8317)


def receipt(items):
    return sha256("\n".join(r["text"] for r in items).encode()).hexdigest()


@torch.no_grad()
def collect(root, seed, items):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    core = source.Flat(
        root,
        workers=1,
        cpu_threads=1,
        seed=seed,
        cortical_shape=(2, 128),
        speech_representation="coincidence",
        collect_telemetry=False,
    )
    try:
        if set(core._id_to_token_raw) != set(range(50257)):
            raise ValueError("full BPE required")
        start = source.clocks(core)
        cues = []
        lexical = []
        ordered = []
        for r in items:
            text = r["text"]
            cue = observe(core, text)
            ids = core.encode_text(text)
            v = cue.tokens
            n = len(v)
            rel = np.linspace(-1, 1, n)
            views = [
                cue.pooled,
                np.mean(rel[:, None] * v, axis=0),
                v[: max(1, n // 2)].mean(0),
                np.mean(v[:-1] * np.roll(v[1:], 7, axis=1), axis=0)
                if n > 1
                else np.zeros(64),
            ]
            ordered.append(np.concatenate([source.normalized(x) for x in views]) / 2)
            lexical.append(concepts.lexical(text, ids))
            cues.append(cue)
        if start != source.clocks(core):
            raise AssertionError("physical time advanced")
        out = {
            "seed": seed,
            "receipt": receipt(items),
            "lexical": np.stack(lexical),
            "ordered": np.stack(ordered),
            "pooled": np.stack([c.pooled for c in cues]),
        }
        for name in ("tokens", "parts"):
            batch = [getattr(c, name) for c in cues]
            out[name] = np.concatenate(batch)
            out[name + "_sizes"] = np.array(list(map(len, batch)))
        return out
    finally:
        core.close()


def from_assets(bpe, seed, items):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / "data" / "gpt2"
        dest.mkdir(parents=True)
        for name, digest in source.ASSETS.items():
            b = (bpe / name).read_bytes()
            if sha256(b).hexdigest() != digest:
                raise ValueError("tokenizer asset mismatch")
            (dest / name).write_bytes(b)
        return collect(root, seed, items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    items = records() + context_rows()
    for seed in SEEDS:
        arrays = from_assets(args.bpe, seed, items)
        print(
            seed,
            len(items),
            len(arrays["tokens"]),
            len(arrays["parts"]),
            flush=True,
        )
        np.savez(args.out / f"{seed}.npz", **arrays)


if __name__ == "__main__":
    main()
