"""Fixed protocol for structure discovery, conditional transport and negative controls."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

import numpy as np

from .discovery import Dictionary, Trace, independent
from .geometry import unit
from .operators import CONTROLS, SpaceGraph

SEEDS = (5101, 5113, 5147)
WORLDS = ("structured", "independent", "random_order", "ec_025", "ec_090")
ARMS = (*CONTROLS, "raw", "validated")


def _encode_ec(x, seed):
    import torch

    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        h = Hippocampus(HippocampusCfg(), seed=seed)
        before = h.tick_n
        result = h.encode_ec(torch.tensor(x, dtype=torch.float32))
        if before != h.tick_n or result.shape != x.shape:
            raise RuntimeError("unexpected EC execution")
        return result.numpy()


def _data(seed, world, count=6, *, extra=0):
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(size=(64, 64)))[0]
    rotations = np.stack(
        [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(count)]
    )
    amplitude = {"ec_025": 0.025, "ec_090": 0.09}.get(world, 0.36)
    inputs = []
    labels = []
    # Draw every nuisance factor in every arm, including unused alternatives.
    # Extra review windows come after the original holdout. Preserve its RNG stream.
    for index, n in enumerate((96, 48, 96, extra)):
        if index == 3:
            if not extra:
                break
            original = rng
            rng = np.random.default_rng([seed, 8672])
        for start in rng.permutation(np.arange(n) % count):
            route = [int(start)]
            z = rng.normal(size=3)
            for _ in range(3):
                c = route[-1]
                vec = q[:, c] + amplitude * q[:, count : count + 3] @ (
                    z / np.linalg.norm(z)
                )
                inputs.append(unit(vec + 0.005 * amplitude * rng.normal(size=64)))
                noise = rng.normal(size=3)
                if world == "fold":
                    radius = np.hypot(z[0], z[1])
                    if radius > 0:
                        a, b = z[:2]
                        z[:2] = ((a * a - b * b) / radius, 2 * a * b / radius)
                z = noise if world == "independent" else rotations[c] @ z
                random_next = int(rng.integers(count))
                route.append(
                    random_next if world == "random_order" else (c + 1) % count
                )
            labels.append(route[:3])
    if extra:
        rng = original
    # New centers occupy a disjoint subspace. No fit or model selection on them.
    for i in range(48):
        inputs.append(
            unit(
                q[:, count + 3 + i % count]
                + amplitude * q[:, count : count + 3] @ rng.normal(size=3) / np.sqrt(3)
            )
        )
    x = np.stack(inputs)
    if world.startswith("ec_"):
        x = _encode_ec(x, seed)
    episodes = tuple(
        Trace(f"e{i}", tuple(x[3 * i : 3 * i + 3])) for i in range(len(labels))
    )
    fit, cal, hold = episodes[:96], episodes[96:144], episodes[144:]
    independent(fit, cal, hold)
    return fit, cal, hold, np.array(labels), np.stack([unit(v) for v in x[-48:]])


def _pair_counts(truth, same):
    expected = truth[:, None] == truth[None, :]
    upper = np.triu(np.ones_like(expected), k=1)
    return {
        "tp": int((upper & expected & same).sum()),
        "fp": int((upper & ~expected & same).sum()),
        "fn": int((upper & expected & ~same).sum()),
    }


def _kmeans(x, y, count=6):
    # Strong control has access to the true number of categories only.
    centers = x[:1]
    for _ in range(count - 1):
        far = np.argmax(1 - (x @ centers.T).max(1))
        centers = np.vstack([centers, x[far]])
    for _ in range(20):
        assignment = (x @ centers.T).argmax(1)
        centers = np.stack(
            [
                unit(x[assignment == i].mean(0)) if np.any(assignment == i) else c
                for i, c in enumerate(centers)
            ]
        )
    return (y @ centers.T).argmax(1)


def _cluster_scores(graph, fit, hold, ood, labels):
    def stack(traces):
        return np.stack([v for t in traces for v in t.signals])

    x = stack(fit)
    y = stack(hold)
    ids = {key: i for i, key in enumerate(graph.book.spaces)}
    assigned = np.array([ids.get(graph.locate(v).key, -1) for v in y])
    oracle = _kmeans(x, y)
    truth = labels[144:].ravel()
    scores = {
        "pairwise_cos": _pair_counts(truth, y @ y.T >= 0.60),
        "kmeans_known_k": _pair_counts(truth, oracle[:, None] == oracle[None, :]),
        "discovery": _pair_counts(
            truth, (assigned[:, None] == assigned[None, :]) & (assigned[:, None] >= 0)
        ),
    }
    # Separate streaming trial: an initial dictionary containing three regimes.
    early = tuple(
        t for t, target in zip(fit, labels[:96], strict=True) if target[0] == 0
    )
    late = tuple(
        t for t, target in zip(fit, labels[:96], strict=True) if target[0] != 0
    )
    a = Dictionary(early)
    b = Dictionary(early + late)
    old = [v for v, k in zip(y, truth, strict=True) if k < 3]
    retained = [u for u in old if a.locate(u).key is not None]
    return {
        "scores": scores,
        "n": len(assigned),
        "covered": int((assigned >= 0).sum()),
        "ood": len(ood),
        "false_accept": sum(graph.locate(v).key is not None for v in ood),
        "growth": {
            "before": len(a.spaces),
            "after": len(b.spaces),
            "old": len(old),
            "routed_before": len(retained),
            "retained": sum(a.locate(u).key == b.locate(u).key for u in retained),
        },
    }


def _compare(graph, x, y, hops):
    losses = {}
    for arm in ARMS:
        if arm == "validated":
            pred = graph.predict(x, hops)
            v = x if pred.vector is None else pred.vector
        else:
            v = x
            for _ in range(hops):
                v = graph.control(v, arm)
        losses[arm] = round(float(np.sum((v - y) ** 2)), 10)
    return {"status": pred.status, "loss": losses}


def _aggregate(rows):
    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "mse": {
            arm: round(sum(r["loss"][arm] for r in rows) / len(rows), 8) for arm in ARMS
        },
    }


def run(seed, world):
    fit, cal, hold, truth, ood = _data(seed, world)
    graph = SpaceGraph(fit, cal)
    book = graph.book
    clusters = _cluster_scores(graph, fit, hold, ood, truth)
    one, two = [], []
    for row in hold:
        one.extend(_compare(graph, x, y, 1) for x, y in pairwise(row.signals))
        two.append(_compare(graph, row.signals[0], row.signals[2], 2))
    links = [
        {
            "from": e.source,
            "to": e.target,
            "status": e.status,
            "fit": [e.support, e.total],
            "cal": [e.validation_support, e.validation_total],
            "errors": {k: round(v, 10) for k, v in e.errors},
        }
        for e in graph.links.values()
    ]
    return {
        "seed": seed,
        "world": world,
        "clusters": clusters,
        "book": {
            "spaces": len(book.spaces),
            "provisional": book.provisional,
            "evicted": book.evicted,
            "ambiguous": book.ambiguous,
            "saturated": book.saturated,
            "repeated": book.repeated,
            "ranks": [s.basis.shape[1] for s in book.spaces.values()],
        },
        "links": links,
        "one": one,
        "two": two,
    }


def summarize(runs):
    summary = {}
    for w in WORLDS:
        group = [r for r in runs if r["world"] == w]
        counts = [r["clusters"] for r in group]
        scores = {}
        for arm in counts[0]["scores"]:
            total = sum((Counter(c["scores"][arm]) for c in counts), Counter())
            scores[arm] = {
                **total,
                "f1": round(
                    2 * total["tp"] / (2 * total["tp"] + total["fp"] + total["fn"]), 6
                ),
            }
        summary[w] = {
            "spaces": [r["book"]["spaces"] for r in group],
            "pairwise": scores,
            "links": dict(Counter(e["status"] for r in group for e in r["links"])),
            "growth": [c["growth"] for c in counts],
            **{
                k: sum(c[k] for c in counts)
                for k in ("covered", "n", "false_accept", "ood")
            },
            **{h: _aggregate([p for r in group for p in r[h]]) for h in ("one", "two")},
        }
    return summary


def evaluate():
    runs = [run(seed, w) for w in WORLDS for seed in SEEDS]
    return {"summary": summarize(runs), "runs": runs}
