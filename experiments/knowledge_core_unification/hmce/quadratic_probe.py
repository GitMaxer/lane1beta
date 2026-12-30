"""Paired ablation of the additional quadratic candidate, including an unseen nonlinear law."""

from __future__ import annotations

from .adaptive_probe import _audit, _summary
from .operators import SpaceGraph
from .space_probe import WORLDS, _aggregate, _data

SEEDS = (5413, 5431, 5449)


def compare(seeds, policies):
    runs, summary = {}, {}
    for world in ("fold", *WORLDS):
        arms = {name: [] for name in policies}
        for seed in seeds:
            for k in (4, 6, 8):
                fit, cal, hold, labels, ood = _data(seed, world, k)
                for arm, results in arms.items():
                    graph = SpaceGraph(
                        fit,
                        cal,
                        neighborhood=True,
                        shared=True,
                        **policies[arm],
                    )
                    results.append(
                        {"seed": seed, "k": k, **_audit(graph, hold, labels[144:], ood)}
                    )
        runs[world] = arms
        info = {arm: _summary(rows) for arm, rows in arms.items()}
        for hops in ("one", "two"):
            pairs = zip(
                *([p for r in rows for p in r[hops]] for rows in arms.values()),
                strict=True,
            )
            both = [
                pair for pair in pairs if all(p["status"] == "forecast" for p in pair)
            ]
            for j, arm in enumerate(arms):
                info[arm][hops]["common"] = (
                    _aggregate([v[j] for v in both]) if both else None
                )
        summary[world] = info
    return {"runs": runs, "summary": summary}


def evaluate():
    return compare(SEEDS, {"linear": {}, "quadratic": {"quadratic": True}})
