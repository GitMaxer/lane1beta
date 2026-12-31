"""Source-disjoint low-rank worlds. Generator coordinates are private to the oracle."""
from __future__ import annotations

import numpy as np

from .body import KnowledgeBody
from .bound_world import FACETS, HOME, ROLES, paired, read_packet, record
from .contract import LABELS
from .superposition import Memory
from .transport import RelationMemory

SEEDS = (10831, 10837, 10847)
PATHS = ("ab", "ba", "aba", "bbab")
TRAIN, CHECK, RANK = 40, 16, 12


def samples(rng, n, radius=.18):
    x = rng.normal(size=(n, RANK))
    return x * (radius / np.linalg.norm(x, axis=1))[:, None]


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(RANK, RANK)))
    return q * np.sign(np.diag(r))


class World:
    def __init__(self, seed, held=12, noise=0.):
        rng = np.random.default_rng(seed)
        local = np.array([[1., -1., 0.], [1., 1., -2.]]) / np.sqrt([[2.], [6.]])
        axes = np.linalg.qr(rng.normal(size=(2*len(FACETS), RANK)))[0]
        self.embedding = axes.T @ np.kron(np.eye(len(FACETS)), local)
        self.maps = {op: rotation(rng) for op in ("a", "b", "replacement")}
        self.rows = {k: samples(rng, TRAIN+CHECK) for k in ("a", "b")}
        self.inputs = samples(rng, held, .14)
        ids = [f"example-{side}-{i}" for i in range(TRAIN+CHECK) for side in "xy"]
        self.queries = [read_packet(f"held-{i}") for i in range(held)]
        self.body = KnowledgeBody(
            "transfer", ids + [f"held-{i}" for i in range(held)] + ["sensor", "chart", "extra"],
            dict.fromkeys(("a", "b", "sense"), ROLES), deep_limit=1024)
        self.pins = {}
        for op in ("a", "b"):
            self.pins[op] = [self.body.write(raw).receipt for raw in
                             self.packets(op, op, "initial", rng=rng, noise=noise)]
        for i, x in enumerate(self.inputs):
            record(self.body, f"obs-{i}", f"held-{i}", self.field(x))

    def packets(self, op, mapping, cohort, *, rng=None, noise=0., place=HOME):
        rows = self.rows[op]
        y = rows @ self.maps[mapping]
        if noise:
            use = rng.choice(TRAIN, round(TRAIN*noise), replace=False)
            y[use] = y[np.roll(use, 1)]
        for i, (x, v) in enumerate(zip(rows, y, strict=True)):
            part = "fit" if i < TRAIN else "validate"
            for who in ("left", "right"):
                yield paired(f"{cohort}-{op}-{i}", f"{cohort}-{part}-{who}", part,
                             f"example-x-{i}", op, f"example-y-{i}",
                             self.field(x), self.field(v), place=place)

    def replace(self, mapping, cohort):
        for p in self.pins["a"]:
            self.body.revoke(p)
        self.pins["a"] = [self.body.write(raw).receipt for raw in self.packets("a", mapping, cohort)]

    def field(self, x):
        return dict(zip(FACETS, map(tuple, (x @ self.embedding).reshape(-1, 3) + 1/3), strict=True))

    def truth(self, x, path, *, changed=False, inverse=False):
        for op in reversed(path) if inverse else path:
            m = self.maps["replacement" if changed and op == "a" else op]
            x = x @ (m.T if inverse else m)
        return x @ self.embedding

    def acquire(self, width):
        return RelationMemory.acquire(Memory.acquire(self.body, ("sense",), width=width),
                                      HOME, ("a", "b"))


def prediction(frame):
    assert frame.status == "inferred"
    data = dict(frame.inferred)
    return np.array([data[LABELS[i]] for i in FACETS]).ravel() - 1/3
