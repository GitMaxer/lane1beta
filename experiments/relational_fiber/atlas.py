"""Learn a restricted translation chart from observed labelled graph cycles.

All predictions are candidates, not facts. No hidden node positions are supplied.
Additive/commutative relations only; incompatible cycles and collisions abstain.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable
import numpy as np

Edge = tuple[str, str, str]  # source, relation, destination


def _potentials(nodes, edges, index):
    """Integer path coordinates in free relation space; cycle residuals."""
    adjacency = defaultdict(list)
    for u, r, v in edges:
        if u not in nodes or v not in nodes or r not in index:
            raise ValueError("unknown node or relation")
        adjacency[u].append((v, index[r], 1))
        adjacency[v].append((u, index[r], -1))
    potentials, components, residuals = {}, {}, []
    for root in sorted(nodes):
        if root in potentials:
            continue
        potentials[root] = np.zeros(len(index), dtype=np.int64)
        components[root] = root
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, j, sign in sorted(adjacency[u]):
                candidate = potentials[u].copy()
                candidate[j] += sign
                if v not in potentials:
                    potentials[v], components[v] = candidate, root
                    queue.append(v)
                else:
                    residuals.append((root, candidate - potentials[v]))
    return potentials, components, residuals


@dataclass(frozen=True)
class Prediction:
    destination: str | None
    status: str  # observed, geometric_candidate, unknown, ambiguous
    reason: str


class RelationAtlas:
    def __init__(self, roles, projection, tol=1e-7):
        self.roles = tuple(roles)
        self.index = {r: i for i, r in enumerate(self.roles)}
        self.projection = np.asarray(projection, dtype=float).copy()
        self.tol = tol

    @classmethod
    def learn(cls, worlds: Iterable[tuple[Iterable[str], Iterable[Edge]]]):
        worlds = [(set(nodes), tuple(edges)) for nodes, edges in worlds]
        roles = sorted({r for _, edges in worlds for _, r, _ in edges})
        if not roles:
            raise ValueError("observed relations required")
        index = {r: i for i, r in enumerate(roles)}
        rows = [residual for nodes, edges in worlds
                for _, residual in _potentials(nodes, edges, index)[2] if residual.any()]
        if rows:
            # Gram matrix is only R×R; avoid a full cycle-count squared SVD.
            # Accumulate in float64, then find its numerical nullspace.
            a = np.asarray(rows, dtype=np.float64)
            eigen, vectors = np.linalg.eigh(a.T @ a)
            threshold = max(1.0, float(eigen[-1])) * 1e-10
            projection = vectors[:, eigen <= threshold]
        else:
            projection = np.eye(len(roles))
        return cls(roles, projection)

    @classmethod
    def independent(cls, roles):
        roles = tuple(sorted(set(roles)))
        return cls(roles, np.eye(len(roles)))

    def chart(self, nodes: Iterable[str], observed: Iterable[Edge]):
        return WorldChart(self, set(nodes), tuple(observed))


class WorldChart:
    def __init__(self, atlas, nodes, observed):
        self.atlas = atlas
        self.nodes = nodes
        self.observed = defaultdict(set)
        for u, r, v in observed:
            self.observed[u, r].add(v)
        raw, self.components, residuals = _potentials(nodes, observed, atlas.index)
        self.coords = {u: p @ atlas.projection for u, p in raw.items()}
        self.invalid = {c for c, p in residuals
                        if np.linalg.norm(p @ atlas.projection) > atlas.tol}
        # Exact distance checks. Spatial index optimization is not
        # implemented: this reference implementation scans only the component.
        self.members = defaultdict(list)
        for u, c in self.components.items():
            self.members[c].append(u)

    def predict(self, u, relation):
        known = self.observed.get((u, relation), set())
        if len(known) == 1:
            return Prediction(next(iter(known)), "observed", "stored edge")
        if len(known) > 1:
            return Prediction(None, "ambiguous", "multiple observed destinations")
        if u not in self.nodes or relation not in self.atlas.index:
            return Prediction(None, "unknown", "unseen node/relation")
        component = self.components[u]
        if component in self.invalid:
            return Prediction(None, "unknown", "incompatible observed cycles")
        offset = self.atlas.projection[self.atlas.index[relation]]
        if np.linalg.norm(offset) <= self.atlas.tol:
            return Prediction(None, "unknown", "collapsed relation")
        # A colliding source does not have a uniquely identified geometric address.
        if sum(np.linalg.norm(self.coords[v] - self.coords[u]) <= self.atlas.tol
               for v in self.members[component]) != 1:
            return Prediction(None, "ambiguous", "source coordinate collision")
        target = self.coords[u] + offset
        hits = [v for v in self.members[component]
                if np.linalg.norm(self.coords[v] - target) <= self.atlas.tol]
        if len(hits) == 1:
            return Prediction(hits[0], "geometric_candidate", "unique chart destination")
        return Prediction(None, "ambiguous" if hits else "unknown",
                          "coordinate collision" if hits else "no observed anchor at destination")
