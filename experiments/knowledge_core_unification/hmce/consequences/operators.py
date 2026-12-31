"""Align commands through their action on independent states.

Assume two ordered slots and approximately orthogonal dynamics on the observed
subspace. Raw physical coordinates, factor numbers and test outcomes are absent
from the learner. Matrix products use row vectors throughout.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..input_geometry.geometry import D
from ..input_geometry.sensory import Stimulus, freeze
from .geometry import CueMap, _vectors, eligible


def polar(x):
    """Nearest orthogonal map, including reflections."""
    u, _, vh = np.linalg.svd(x, full_matrices=False)
    return u @ vh


@dataclass(frozen=True, eq=False)
class Observations:
    before: np.ndarray
    after: np.ndarray

    def __post_init__(self):
        n = len(self.before)
        if not 3 <= n <= 256:
            raise ValueError("need 3 to 256 transitions")
        for name in ("before", "after"):
            object.__setattr__(self, name, freeze(_vectors(getattr(self, name), n)))


@dataclass(frozen=True, eq=False)
class Catalogue:
    basis: np.ndarray
    actions: np.ndarray

    @classmethod
    def fit(cls, reference):
        if len(reference) != D:
            raise ValueError("64 demonstrated actions required")
        x = np.concatenate([r.before for r in reference]).astype(float)
        _, s, v = np.linalg.svd(x, full_matrices=False)
        rank = int((s > s[0] * 0.02).sum())
        if not 2 <= rank <= D:
            raise ValueError("missing variation")
        basis = freeze(v[:rank].T)
        return cls(basis, freeze(np.stack([identify(basis, r) for r in reference])))

    def scores(self, action):
        # A common set of orthonormal probes on the learned support.
        if action is None:
            return np.zeros(D)
        return -np.mean((self.actions - action) ** 2, axis=(1, 2))

    def predict(self, action, states):
        if action is None:
            return None
        x = _vectors(states, len(states))
        z = x @ self.basis
        if np.any(
            np.linalg.norm(x - z @ self.basis.T, axis=1)
            > 0.05 * np.linalg.norm(x, axis=1)
        ):
            return None
        return z @ action @ self.basis.T


class UnresolvedTransition(ValueError):
    """The observation cannot support inversion in all active directions."""


def identify(basis, obs):
    x = obs.before.astype(float) @ basis
    y = obs.after.astype(float) @ basis
    matrix, _, rank, s = np.linalg.lstsq(x, y, rcond=0.02)
    if rank != basis.shape[1] or s[-1] < 1e-6:
        raise UnresolvedTransition("unexcited input direction")
    strength = np.linalg.svd(matrix, compute_uv=False)
    if strength[-1] < 0.05:
        raise UnresolvedTransition("transformation collapses a direction")
    return polar(matrix)


@dataclass(frozen=True, eq=False)
class Lesson:
    left: Stimulus
    right: Stimulus
    states: Observations


def slots(cues):
    # The identifier is a repeated signal, not a simulator index. The vocabulary
    # lives in the order of first observation after the episode shuffle.
    unique = {}
    rows = []
    for c in cues:
        unique.setdefault(c.tokens.tobytes(), (len(unique), c))
        rows.append(unique[c.tokens.tobytes()][0])
    if not 2 <= len(unique) <= D:
        raise ValueError("need 2 to 64 distinct expressions per slot")
    field = CueMap.fit([c for _, c in unique.values()], np.eye(D)[: len(unique)])
    return field, np.array(rows)


def synchronize(edges, n, m):
    """Solve a connection Laplacian per component. No extrapolation across cuts."""
    d = len(next(iter(edges.values())))
    adj = np.zeros((n + m, n + m))
    graph = np.zeros((n + m, d, n + m, d))
    for (i, j), matrix in edges.items():
        adj[i, n + j] = adj[n + j, i] = 1
        graph[i, :, n + j, :] = matrix
        graph[n + j, :, i, :] = matrix.T
    result = {}
    pending = set(range(n + m))
    while pending:
        component = {min(pending)}
        while True:
            neighbors = set(np.flatnonzero(adj[sorted(component)].sum(0)))
            if neighbors <= component:
                break
            component.update(neighbors)
        pending -= component
        ids = sorted(component)
        block = graph[ids][:, :, ids, :].reshape(len(ids) * d, -1)
        degree = adj[ids].sum(1)
        laplacian = np.diag(np.repeat(degree, d)) - block
        _, vectors = np.linalg.eigh(laplacian)
        frames = polar(vectors[:, :d].reshape(len(ids), d, d))
        for a, i in enumerate(ids):
            for b, j in enumerate(ids):
                if i < n <= j:
                    result[i, j - n] = freeze(frames[a] @ frames[b].T)
    return result


@dataclass(frozen=True, eq=False)
class ActionSpace:
    left: CueMap
    right: CueMap
    edges: MappingProxyType
    completed: MappingProxyType
    rejected: int

    @classmethod
    def fit(cls, bank, lessons):
        left, u = slots([r.left for r in lessons])
        right, v = slots([r.right for r in lessons])
        edges = {}
        if len(set(zip(u, v, strict=True))) != len(lessons):
            raise ValueError("aggregate repeated transitions before fitting")
        for i, j, r in zip(u, v, lessons, strict=True):
            try:
                edges[i, j] = freeze(identify(bank.basis, r.states))
            except UnresolvedTransition:
                continue
        completed = synchronize(edges, len(set(u)), len(set(v))) if edges else {}
        return cls(
            left,
            right,
            MappingProxyType(edges),
            MappingProxyType(completed),
            len(lessons) - len(edges),
        )

    def locate(self, first, second):
        signals = np.stack(
            [m.predict([c])[0] for m, c in ((self.left, first), (self.right, second))]
        )
        if not eligible(signals).all():
            return None
        return tuple(map(int, signals.argmax(1)))

    def action(self, first, second, *, mode="sync"):
        key = self.locate(first, second)
        if key is None:
            return None
        if mode == "sync":
            return self.completed.get(key)
        if mode == "seen":
            return self.edges.get(key)
        if mode not in ("rectangle", "reverse", "sum"):
            raise ValueError("unknown composition")
        if key in self.edges:
            return self.edges[key]
        i, j = key
        paths = []
        for (u, v), via in self.edges.items():
            a, b = self.edges.get((i, v)), self.edges.get((u, j))
            if a is not None and b is not None:
                if mode == "sum":
                    paths.append(a - via + b)
                else:
                    if mode == "reverse":
                        a, b = b, a
                    paths.append(a @ via.T @ b)
        return polar(np.mean(paths, axis=0)) if paths else None

    @property
    def execution_permitted(self):
        return False
