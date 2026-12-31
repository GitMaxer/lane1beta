"""Fit on the source split and propose a typed microfield for arbitrary text."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .collect import SEEDS, from_assets
from .context import Reader, ScopeMap
from .corpus import context_rows, records
from .experiment import batch
from .geometry import LABELS, STATES, Geometry


def fit_reader(items, cues, *, intersection=True):
    def split(names):
        positions = [i for i, r in enumerate(items) if r["split"] in names]
        return [cues[i] for i in positions], [items[i] for i in positions]

    def column(rows, key):
        return [r[key] for r in rows]

    train, fit = split(("fit", "extra"))
    val, cal = split(("cal",))
    contexts, examples = split(("context",))
    topics = Geometry.fit(
        train,
        column(fit, "axis"),
        column(fit, "state"),
        column(fit, "group"),
        retain_length=intersection,
    )
    labels = np.array(
        [r["axis"] * STATES + r["state"] if r["axis"] >= 0 else -1 for r in cal]
    )
    topics = topics.calibrated(
        val, labels, column(cal, "group"), intersection=intersection
    )
    stance = ScopeMap.fit(
        contexts,
        column(examples, "state"),
        column(examples, "frame"),
        column(examples, "group"),
    )
    return Reader(topics, stance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    items = [
        r for r in records() if r["split"] in ("fit", "extra", "cal")
    ] + context_rows()
    items = [r for r in items if r["split"] != "switch" and r["split"] != "mention"]
    examples = [{"text": t} for t in args.texts]
    cues = batch(from_assets(args.bpe, args.seed, items + examples))
    reader = fit_reader(items, cues[: len(items)])
    for text, cue in zip(args.texts, cues[len(items) :], strict=True):
        proposal = reader.propose(cue)
        field = proposal.microfield()
        print(
            json.dumps(
                {
                    "text": text,
                    "raw_top_two": [
                        LABELS[i]
                        for i in np.argsort(-proposal.matrix)[:2]
                        if proposal.matrix[i] > 0
                    ],
                    "admitted": proposal.accepted,
                    "candidates": proposal.top_two,
                    "poles": field.weights(proposal.top_two[0])
                    if proposal.accepted
                    else None,
                    "execution_permitted": proposal.execution_permitted,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
