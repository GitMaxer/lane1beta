"""Finite spaces of directional transformations. Preserve the programs inside each class."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from .discovery import frozen
from .geometry import unit

MAX_STEPS = 8
MAX_PROGRAMS = 320
MAX_TRIALS = 128
MIN_STRENGTH = 0.80
RADIUS = 0.075
Path = tuple[int, ...]


def _signature(x):
    return sha256(np.rint(x * 1e10).astype("<i8").tobytes()).digest()


def _receipts(*splits):
    return (
        frozenset(t.group for part in splits for t in part),
        frozenset(_signature(x) for part in splits for t in part for x in t.signals),
    )


def _normalize(matrix):
    scale = np.linalg.norm(matrix, ord=2)
    if not np.isfinite(scale) or scale < 1e-10:
        return None
    return frozen(matrix / scale)


@dataclass(frozen=True, eq=False)
class Program:
    path: Path
    matrix: np.ndarray
    parents: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class LawSpace:
    """One approximate action in matrix space, with potentially distinct explanations."""

    center: np.ndarray
    radius: float
    members: tuple[Program, ...]

    def lower_bound(self, x, y):
        """Conservative batch loss bound for unit rows, prior to expanding recipes."""
        z = x @ self.center
        norm = np.linalg.norm(z, axis=1)
        safe = norm > 1e-10
        bound = np.zeros_like(norm)
        # Each Frobenius-normalized member maps a unit input within radius
        # of z. Normalization can stretch that gap by at most 2 / ||z||.
        scale = norm[safe]
        distance = np.linalg.norm(z[safe] / scale[:, None] - y[safe], axis=1)
        bound[safe] = np.maximum(0, distance - 2 * self.radius / scale)
        return float(np.mean(bound**2))


@dataclass(frozen=True)
class Level:
    length: int
    spaces: tuple[LawSpace, ...]
    attempts: int
    incompatible: int
    status: str

    @property
    def programs(self):
        return tuple(p for s in self.spaces for p in s.members)


def _cluster(programs):
    """Complete-link diameter in Frobenius-normalized matrix coordinates."""
    if not programs:
        return ()
    flat = np.stack([p.matrix.ravel() for p in programs])
    directions = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    near = directions @ directions.T >= 1.0 - 0.5 * RADIUS**2
    groups = []
    for i in range(len(programs)):
        for group in groups:
            if all(near[i, j] for j in group):
                group.append(i)
                break
        else:
            groups.append([i])
    spaces = []
    for group in groups:
        points = directions[group]
        center = points.mean(axis=0)
        center /= np.linalg.norm(center)
        radius = float(np.linalg.norm(points - center, axis=1).max())
        spaces.append(
            LawSpace(
                frozen(center.reshape(64, 64)),
                radius,
                tuple(programs[i] for i in group),
            )
        )
    return tuple(spaces)


def _compose(left, right):
    length = left.length + right.length
    size = len(left.programs) * len(right.programs)
    if size > MAX_PROGRAMS:
        return Level(length, (), size, 0, "budget")
    programs = []
    for i, ls in enumerate(left.spaces):
        for j, rs in enumerate(right.spaces):
            # Compose whole parent families, but never replace a member by the
            # family average. Such substitution destroys intervention identity.
            for a in ls.members:
                for b in rs.members:
                    matrix = a.matrix @ b.matrix
                    if np.linalg.norm(matrix) < MIN_STRENGTH * np.linalg.norm(a.matrix):
                        continue
                    normalized = _normalize(matrix)
                    if normalized is not None:
                        programs.append(Program(a.path + b.path, normalized, (i, j)))
    return Level(
        length,
        _cluster(programs),
        size,
        size - len(programs),
        "ready" if programs else "incompatible",
    )


class LawHierarchy:
    """Learned 64D residual directions. No new UKC anchors or execution authority."""

    def __init__(self, graph, steps=4, *, _current=None):
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
            raise ValueError("one to eight steps required")
        self._graph = graph
        self._current = _current
        self._steps = steps
        self.atoms = tuple(graph.concepts)
        programs = []
        # A spectrum by itself does not specify movement in an observed frame.
        for i, c in enumerate(self.atoms):
            m = _normalize(c.matrix)
            if m is not None:
                programs.append(Program((i,), m))
        self._matrices = MappingProxyType({p.path[0]: p.matrix for p in programs})
        first = Level(
            1,
            _cluster(programs),
            len(self.atoms),
            len(self.atoms) - len(programs),
            "ready" if programs else "no_laws",
        )
        levels = {1: first}
        for n in range(2, steps + 1):
            if levels[n - 1].status != "ready":
                break
            levels[n] = _compose(levels[n // 2], levels[n - n // 2])
        self.levels = MappingProxyType(levels)
        self.top = levels[max(levels)]

    @property
    def steps(self):
        return self._steps

    @property
    def current(self):
        return self._current is None or self._current() is self._graph

    @property
    def status(self):
        return self.top.status if self.current else "stale"

    def _apply(self, path, x):
        """Check each intermediate orientation, including paths created by interventions."""
        v = unit(x)
        for token in path:
            y = v @ self._matrices[token]
            if np.linalg.norm(y) < MIN_STRENGTH:
                return None
            v = unit(y)
        return v

    def screen(self, facts):
        """Endpoint-only scores. These candidates have not passed intervention checks."""
        from .interventions import screen

        return screen(self, facts)

    def narrow(self, facts, probes):
        """Use incomplete evidence to choose another test, never to issue a forecast."""
        from .interventions import narrow

        return narrow(self, facts, probes)

    def verify(self, facts, probes):
        from .interventions import verify

        return verify(self, facts, probes)
