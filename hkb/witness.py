"""Interrogate measurement paths before treating agreement as replication."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import numpy as np
from .core import _names, digest
from .panels import Origin


class Unresolved(Exception):
    """Valid experiment, insufficient evidence to issue a mechanism."""


@dataclass(frozen=True)
class Source:
    name: str
    lineage: tuple = ()

    def __post_init__(self):
        if type(self.lineage) is not tuple:
            raise ValueError("immutable lineage required")
        _names(self.name, *self.lineage)

    @property
    def groups(self):
        return frozenset((self.name, *self.lineage))


@dataclass(frozen=True)
class Rig:
    """One experiment namespace, ordered U07 laws, opaque ports and chains."""
    name: str
    laws: tuple
    ports: tuple
    sources: tuple
    switch: bool = False

    def __post_init__(self):
        if not all(type(v) is tuple for v in (self.laws, self.ports, self.sources)):
            raise ValueError("immutable design required")
        _names(self.name, *self.ports)
        if type(self.switch) is not bool or not all(isinstance(s, Source) for s in self.sources):
            raise ValueError("invalid contact or source declaration")
        heads = {law.head for law in self.laws}
        used = {k for law in self.laws for k in law.operator.inputs}
        used.update(k for law in self.laws for k, _ in law.conditions)
        groups = frozenset(g for law in self.laws for g in law.sources)
        if (len(heads) != len(self.laws) or len(heads) < 3 or heads & used
                or len(set(self.ports)) != len(self.ports) or not 2 <= len(self.ports) <= 8
                or (heads | used) & set(self.ports) or not 4 <= len(self.sources) <= 15
                or len({s.name for s in self.sources}) != len(self.sources)
                or any(s.groups & groups for s in self.sources)):
            raise ValueError("invalid or dependent design")

    @property
    def key(self):
        return digest([self.name, [law.key for law in self.laws], self.ports,
                       [vars(s) for s in self.sources], self.switch])


@dataclass(frozen=True)
class Request:
    """None releases a node. Rows with equal block number share disturbances."""
    rig: str
    kind: str
    sources: tuple
    settings: tuple
    blocks: tuple
    route: tuple  # slot -> physical output
    repeat: int

    @property
    def key(self):
        return digest(vars(self))

    @property
    def subjects(self):
        prefix = self.key
        return tuple(f"{prefix}.{i}" for i in range(len(self.blocks)))


@dataclass(frozen=True)
class Packet:
    """Executed assignments and signed residuals [polarity, source, row, law]."""
    executed: Request
    subjects: tuple
    readings: np.ndarray


class Acquisition:
    def __init__(self, rig, read, *, routing="fixed", seed=0):
        self.rig, self._read = rig, read
        identity = tuple(range(len(rig.laws)))
        if routing != "fixed" and not rig.switch:
            raise ValueError("the rig cannot switch contacts")
        if routing == "fixed":
            self.routes = (identity,)
        elif routing in ("cyclic", "five", "adaptive"):
            count = 3 if routing == "cyclic" else 5
            if count > len(identity):
                raise ValueError("not enough distinct contacts")
            self.routes = tuple(identity[i:]+identity[:i] for i in range(count))
        elif routing == "random":
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(11,)))
            self.routes = (identity,) + tuple(tuple(rng.permutation(identity).tolist())
                                              for _ in range(2))
        else:
            raise ValueError("unknown routing")
        self._expand = routing == "adaptive"
        self.conflicts = 0
        self.trace = []
        self._keys = set()
        groups = frozenset(g for law in rig.laws for g in law.sources)
        self.origin = Origin(groups.union(*(s.groups for s in rig.sources)),
                             frozenset(), frozenset())

    def ask(self, kind, sources, settings, blocks=None):
        sources = tuple(sources)
        valid = {s.name for s in self.rig.sources}
        if (not sources or len(set(sources)) != len(sources) or not set(sources) <= valid
                or kind not in ("standard", "disconnected", "scan", "release", "transfer", "mediation")):
            raise ValueError("unknown or repeated source or intervention")
        rows = tuple(tuple(row) for row in settings)
        labels = tuple(range(len(rows))) if blocks is None else tuple(blocks)
        width = len(self.rig.sources) if kind == "standard" else len(self.rig.ports)
        if not rows or len(labels) != len(rows) or any(
                len(r) != width or any(v is not None and not -1 <= v <= 1 for v in r)
                for r in rows):
            raise ValueError("invalid experiment")
        routes = self.routes[:1] if kind in ("standard", "disconnected") else self.routes
        samples = []
        for i, route in enumerate(routes):
            if i == 3 and self._expand and not self.conflicts:
                if np.max(np.ptp([s[0] for s in samples], axis=0)) <= .01:
                    break
            q = Request(self.rig.key, kind, sources, rows, labels, route, i)
            samples.append(self._capture(q))
        if len(samples) == 1:
            return samples[0]
        odd, even = zip(*samples)
        ordered = np.sort(odd, axis=0)
        self.conflicts += int(np.count_nonzero(ordered[-1]-ordered[0] > .01))
        # A strict majority must fit inside one tolerance interval.
        half = len(samples)//2
        if np.any(np.min(ordered[half:]-ordered[:-half], axis=0) > .01):
            raise Unresolved("route_conflict")
        return ordered[half], np.median(even, axis=0)

    def _capture(self, q):
        rows, sources, kind = q.settings, q.sources, q.kind
        stamp = q.key
        if stamp in self._keys:
            raise ValueError("repeated experiment")
        self._keys.add(stamp)
        p = self._read(q)
        if p.executed != q or p.subjects != q.subjects:
            raise ValueError("wrong exposure, arm order, controls, block or source")
        x = np.array(p.readings, dtype="<f8", copy=True, order="C")
        if (x.shape != (2, len(sources), len(rows), len(self.rig.laws))
                or not np.isfinite(x).all()):
            raise ValueError("incomplete or nonfinite signed observations")
        receipt = digest([stamp, sha256(x.tobytes()).hexdigest()])
        self.trace.append((kind, stamp, receipt, len(rows), len(sources)))
        self.origin = self.origin.separate(Origin(frozenset(), frozenset(p.subjects),
                                                  frozenset((receipt,))))
        x = x[..., np.argsort(q.route)]
        return (x[0]-x[1])/2, (x[0]+x[1])/2


@dataclass(frozen=True)
class Independence:
    status: str
    groups: tuple
    links: tuple
    excluded: tuple
    rank: int
    discovery: tuple
    audit: tuple

    @property
    def pairs(self):
        return tuple(pair for group in self.groups for pair in combinations(group, 2))


def _partition(sources, links, excluded, rank):
    # Connected components, including transitive and declared common roots.
    groups = {s.name: {s.name} for s in sources}
    for a, b, _ in links:
        union = groups[a] | groups[b]
        for k in union:
            groups[k] = union
    parts = tuple(sorted(set(tuple(sorted(g)) for g in groups.values())))
    heads = [min(remaining) for group in parts if (remaining := set(group)-excluded)]
    ok = len(heads) >= 4
    return Independence("ready" if ok else "insufficient_sources", parts,
                        tuple(sorted(links)), tuple(sorted(excluded)), rank,
                        tuple(heads[:2]) if ok else (), tuple(heads[2:4]) if ok else ())


def codes(n, seed, policy):
    """Eight combinations for six chains, same cost for the random control."""
    m = 1 << n.bit_length()
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(9,)))
    if policy == "random":
        return rng.choice([-1., 1.], size=(m, n))
    if policy != "orthogonal":
        raise ValueError("unknown calibration policy")
    h = np.ones((1, 1))
    while len(h) < m:
        h = np.block([[h, h], [h, -h]])
    return h[rng.permutation(m), 1:n+1]


def inspect_sources(acquisition, *, seed, policy="orthogonal"):
    rig = acquisition.rig
    names = tuple(s.name for s in rig.sources)
    links = set()
    for a, b in combinations(rig.sources, 2):
        if a.groups & b.groups and policy != "names":
            links.add((a.name, b.name, "lineage"))
    if policy in ("names", "metadata"):
        return _partition(rig.sources, links, set(), 0)
    n = len(names)
    design = np.repeat(codes(n, seed, policy), 16, axis=0)
    x = np.column_stack((np.ones(len(design)), design))
    odd, even = acquisition.ask("standard", names, design.tolist())
    # Reverse the physical standard upstream of an additive electronics path.
    # Odd response should be 0.2. The even response carries injected codes.
    matrix = even.transpose(1, 0, 2).reshape(len(x), -1)
    fit, _, rank, _ = np.linalg.lstsq(x, matrix, rcond=1e-10)
    if rank != n+1:
        return Independence("unidentified", (), (), (), int(rank), (), ())
    gain = np.max(abs(fit[1:].reshape(n, n, -1)), axis=2)
    residual = (matrix-x@fit).reshape(len(x), n, -1)
    norm = np.linalg.norm(residual, axis=0)
    residual /= np.maximum(norm, 1e-10)
    excluded = set()
    # With the plant disconnected, replay the physical port commands. A
    # polarity-following electrical feedthrough survives simple reversal.
    pulses = np.vstack((np.eye(len(rig.ports)), -np.eye(len(rig.ports))))*.65
    sham, _ = acquisition.ask("disconnected", names, pulses.tolist())
    for i, name in enumerate(names):
        if (gain[i, i] < .035 or np.max(abs(odd[i]-.2)) > .025
                or np.max(abs(sham[i])) > .025):
            excluded.add(name)
    for i, j in combinations(range(n), 2):
        if max(gain[i, j], gain[j, i]) > .025:
            links.add((names[i], names[j], "transfer"))
        similarity = np.max(abs(residual[:, i].T @ residual[:, j]))
        if similarity > .75:
            links.add((names[i], names[j], "residual"))
    return _partition(rig.sources, links, excluded, int(rank))
