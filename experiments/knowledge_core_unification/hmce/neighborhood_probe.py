"""Fresh variable-cardinality replication. Labels enter metrics and the known-K control only."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .adaptive_probe import _audit, _summary
from .discovery import Trace
from .operators import SpaceGraph
from .space_probe import WORLDS, _data, _kmeans, _pair_counts

SEEDS = (5303, 5323, 5347)


def evaluate():
    runs = {}
    summary = {}
    noise = []
    for world in WORLDS:
        arms = {"fixed": [], "neighbors": []}
        oracle = Counter()
        for seed in SEEDS:
            for k in (4, 6, 8):
                fit, cal, hold, labels, ood = _data(seed, world, k)
                train = np.vstack([s for t in fit for s in t.signals])
                test = np.vstack([s for t in hold for s in t.signals])
                known = _kmeans(train, test, k)
                oracle.update(
                    _pair_counts(labels[144:].ravel(), known[:, None] == known[None, :])
                )
                for arm, results in arms.items():
                    graph = SpaceGraph(
                        fit, cal, neighborhood=arm == "neighbors", shared=True
                    )
                    results.append(
                        {"seed": seed, "k": k, **_audit(graph, hold, labels[144:], ood)}
                    )
        runs[world] = arms
        summary[world] = {arm: _summary(rows) for arm, rows in arms.items()}
        summary[world]["known_k"] = {
            **oracle,
            "f1": round(
                2 * oracle["tp"] / (2 * oracle["tp"] + oracle["fp"] + oracle["fn"]), 6
            ),
        }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        random = tuple(
            Trace(f"noise{i}", tuple(rng.normal(size=(3, 64)))) for i in range(144)
        )
        graph = SpaceGraph(random[:96], random[96:], neighborhood=True, shared=True)
        noise.append(
            {
                "seed": seed,
                "spaces": len(graph.book.spaces),
                "unconfirmed": graph.book.provisional,
                "links": len(graph.links),
            }
        )
    return {"runs": runs, "summary": summary, "noise": noise}
