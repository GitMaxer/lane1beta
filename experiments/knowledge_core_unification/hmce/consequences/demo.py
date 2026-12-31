"""Fit once on demonstrations and read arbitrary phrases without their outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..input_geometry.collect import SEEDS, from_assets
from ..input_geometry.corpus import context_rows, records
from ..input_geometry.experiment import batch
from ..schema import LABELS
from .geometry import GroundedRouter, changes, scene
from .panels import panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    items = records() + context_rows()
    data = panels(r["text"] for r in items)
    train = [r for r in items if r["split"] in ("fit", "extra")]
    columns = ("start", "finish", "lesson", "before", "after")
    extra = [text for key in columns for text in data[key]] + args.texts
    if not all(t.strip() for t in args.texts):
        raise ValueError("nonempty query required")
    inputs = train + [{"text": " " + text.strip()} for text in extra]
    cues = batch(from_assets(args.bpe, args.seed, inputs))
    n = len(train)
    d = len(LABELS)
    samples = {
        name: cues[n + i * d : n + (i + 1) * d] for i, name in enumerate(columns)
    }
    reference = changes(scene(samples["start"]), scene(samples["finish"]))
    effects = changes(scene(samples["before"]), scene(samples["after"]))
    # The reader is never shown the pairing of the two vocabularies.
    order = np.random.default_rng(42).permutation(d)
    router = GroundedRouter.fit(
        cues[:n],
        [r["axis"] for r in train],
        [r["state"] for r in train],
        [r["group"] for r in train],
        reference,
        np.arange(d),
        [samples["lesson"][i] for i in order],
        effects[order],
    )
    for text, cue in zip(args.texts, cues[n + len(columns) * d :], strict=True):
        route = router.route(cue)
        print(
            json.dumps(
                {
                    "text": text,
                    "raw_top_two": route.ranking,
                    "supported_candidates": route.supported_candidates,
                    "via_effect": route.via_effect,
                    "execution_permitted": route.execution_permitted,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
