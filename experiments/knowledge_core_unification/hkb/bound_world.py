"""Source-disjoint synthetic world for the HKB-04 falsification panels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .body import KnowledgeBody
from .contract import LABELS, SPATIAL_EVENT, SPATIAL_QUERY, encode
from .example import vertex
from .relation_example import event
from .trajectory import freeze

SEEDS = (9413, 9431, 9437)
FACETS = (8, 9, 17, 27, 35, 43, 50, 62)
HOME = ("lab", "north", 7)
PATHS = (("a", "b"), ("b", "a"), ("a", "a", "b"), ("b", "b", "a", "b"))
ROLES = ("agent", "patient")


def _micro(state):
    return {LABELS[k]: list(p) for k, p in state.items()}


def _levels(state):
    return {LABELS[k]: (k * 7 + 1) % 64 for k in state}


def apply(state, mapping):
    output = {}
    for i, w in state.items():
        dest, perm = mapping[i]
        p = [0.0] * 3
        for j, k in enumerate(perm):
            p[k] = w[j]
        output[dest] = tuple(p)
    return output


def target(state, path, maps):
    for op in path:
        state = apply(state, maps[op])
    return state


def _mapping(rng):
    return {
        i: (int(j), tuple(map(int, rng.permutation(3))))
        for i, j in zip(FACETS, rng.permutation(FACETS), strict=True)
    }


def _matchings(rng):
    # One validation and four training matchings. Every input vertex has
    # four distinct neighbours in fit. No ordered-example duplication.
    ids = list(map(int, rng.permutation(FACETS)))
    for r in range(5):
        for i, j in zip(ids[:4], ids[:3:-1], strict=True):
            for pole in range(3):
                yield r, {i: tuple(vertex(pole)), j: tuple(vertex((pole + r) % 3))}
        ids = [ids[0], ids[-1], *ids[1:-1]]


def paired(
    key, group, partition, left, op, right, before, after, *, place=HOME, revision=0
):
    return event(
        key,
        group,
        left,
        op,
        right,
        partition=partition,
        revision=revision,
        scope=place[0],
        context=place[1],
        time=place[2],
        version=SPATIAL_EVENT,
        before=_micro(before),
        after=_micro(after),
        before_levels=_levels(before),
        after_levels=_levels(after),
    )


def calibration(seed):
    rng = np.random.default_rng(seed)
    maps = {op: _mapping(rng) for op in ("a", "b")}
    training = []
    for op, law in maps.items():
        for r, state in _matchings(rng):
            training.append(
                ("fit" if r < 4 else "validate", op, state, apply(state, law))
            )
    ids = [f"train-{i}" for i in rng.permutation(2 * len(training))]
    body = KnowledgeBody(
        "calibration", ids, dict.fromkeys(maps, ROLES), deep_limit=2048
    )
    for k, (part, op, start, end) in enumerate(training):
        for replica in ("p", "q"):
            body.write(
                paired(
                    f"cal-{k}",
                    part + "-" + replica,
                    part,
                    ids[2 * k],
                    op,
                    ids[2 * k + 1],
                    start,
                    end,
                )
            )
    return body, maps, training


def read_packet(
    subject, *, place=HOME, reverse=False, uncertain=False, provenance="held"
):
    return encode(
        {
            "version": SPATIAL_QUERY,
            "scope": place[0],
            "context": place[1],
            "time": place[2],
            "cue64": [0.0] * 64,
            "micro": {},
            "levels": {},
            "uncertain": uncertain,
            "provenance": provenance,
            "orientations": [
                {
                    "predicate": "sense",
                    "identity": subject,
                    "from_role": ROLES[int(reverse)],
                    "to_role": ROLES[int(not reverse)],
                    "confidence": 1.0,
                }
            ],
        }
    )


def report(key, group, who, state, revision=0, place=HOME):
    return paired(
        key,
        group,
        "fit",
        who,
        "sense",
        "sensor",
        {},
        state,
        place=place,
        revision=revision,
    )


def record(body, key, who, state, revision=0, place=HOME, groups=("red", "blue")):
    return [
        body.write(
            report(key, g, who, state, revision, place),
            expected_prior=revision - 1 if revision else None,
        ).receipt
        for g in groups
    ]


def draws(seed, n):
    rng = np.random.default_rng(seed + 10000)
    out = {}
    for k in rng.permutation(n):
        state = {}
        for i in rng.choice(FACETS, 4, replace=False):
            p = (
                vertex(int(rng.integers(3)))
                if k % 2 == 0
                else rng.dirichlet(np.ones(3))
            )
            state[int(i)] = tuple(map(float, p))
        out[f"held-{k}"] = state
    return out


@dataclass
class World:
    body: KnowledgeBody
    states: dict
    queries: dict
    receipts: dict


def world(seed, n=12, *, reserved=()):
    states = draws(seed, n)
    body = KnowledgeBody(
        "measurement", [*states, *reserved, "sensor"], {"sense": ROLES}
    )
    receipts = {
        who: record(body, "obs-" + who, who, state) for who, state in states.items()
    }
    return World(body, states, {who: read_packet(who) for who in states}, receipts)


def demo(seed=9413):
    from .superposition import Memory
    from .trajectory import travel

    training, _, _ = calibration(seed)
    p = freeze(training, HOME, ("a", "b"))
    w = world(seed)
    m = Memory.acquire(w.body, ("sense",), seed=seed)
    return travel(m, p, w.queries["held-0"], PATHS[0])


if __name__ == "__main__":
    print(demo().wire().decode())
