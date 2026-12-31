"""Fresh cohorts and a crossed scale x operator ablation after the fixed pilot."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

import numpy as np

from .discovery import Trace
from .operators import SpaceGraph
from .space_probe import WORLDS, _aggregate, _compare, _data, _pair_counts

SEEDS = (5209, 5231, 5261)
POLICIES = {
    "fixed_local": (False, False),
    "fixed_choice": (False, True),
    "scale_local": (True, False),
    "scale_choice": (True, True),
}


def _audit(graph, hold, labels, ood):
    book = graph.book
    ids = {key: i for i, key in enumerate(book.spaces)}
    codes = np.array(
        [ids.get(book.locate(x).key, -1) for row in hold for x in row.signals]
    )
    equal = (codes[:, None] == codes[None, :]) & (codes[:, None] >= 0)
    one, two = [], []
    for row in hold:
        one.extend(_compare(graph, a, b, 1) for a, b in pairwise(row.signals))
        two.append(_compare(graph, row.signals[0], row.signals[2], 2))
    return {
        "spaces": len(ids),
        "threshold": book.threshold,
        "refusals": {
            "saturated": book.saturated,
            "evicted": book.evicted,
            "repeated": book.repeated,
            "ambiguous": book.ambiguous,
            "provisional": book.provisional,
        },
        "links": dict(Counter(e.status for e in graph.links.values())),
        "pairs": _pair_counts(labels.ravel(), equal),
        "coverage": int((codes >= 0).sum()),
        "n": len(codes),
        "false_accept": sum(book.locate(x).key is not None for x in ood),
        "ood": len(ood),
        "one": one,
        "two": two,
    }


def _summary(runs):
    counts = sum((Counter(r["pairs"]) for r in runs), Counter())
    result = {
        "spaces": [r["spaces"] for r in runs],
        "threshold": [r["threshold"] for r in runs],
        "f1": round(
            2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"]), 6
        ),
        "links": dict(sum((Counter(r["links"]) for r in runs), Counter())),
        **{
            k: sum(r[k] for r in runs) for k in ("coverage", "n", "false_accept", "ood")
        },
    }
    for hops in ("one", "two"):
        rows = [row for run in runs for row in run[hops]]
        accepted = [row for row in rows if row["status"] == "forecast"]
        result[hops] = {
            "all": _aggregate(rows),
            "accepted": _aggregate(accepted) if accepted else None,
        }
    return result


def evaluate():
    runs = {w: {k: [] for k in POLICIES} for w in WORLDS}
    noise = []
    for seed in SEEDS:
        for world in WORLDS:
            fit, cal, hold, labels, ood = _data(seed, world)
            for name, (multi, shared) in POLICIES.items():
                graph = SpaceGraph(fit, cal, multiscale=multi, shared=shared)
                runs[world][name].append(
                    {"seed": seed, **_audit(graph, hold, labels[144:], ood)}
                )
        rng = np.random.default_rng(seed)
        random = tuple(
            Trace(f"noise{i}", tuple(rng.normal(size=(3, 64)))) for i in range(144)
        )
        graph = SpaceGraph(random[:96], random[96:], multiscale=True, shared=True)
        noise.append(
            {
                "seed": seed,
                "spaces": len(graph.book.spaces),
                "evicted": graph.book.evicted,
                "links": len(graph.links),
                "validated": sum(
                    e.status.startswith("validated") for e in graph.links.values()
                ),
            }
        )
    return {
        "runs": runs,
        "noise": noise,
        "summary": {
            w: {k: _summary(rows) for k, rows in arms.items()}
            for w, arms in runs.items()
        },
    }
