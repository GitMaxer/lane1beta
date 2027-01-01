"""Identify anonymous commands that write to the same part of a mixed signal."""

from dataclasses import dataclass

import numpy as np

from ..active_causality.model import TOLERANCE
from ..active_causality.observations import Receipt, vector
from ..discovery import frozen
from ..schema import _ref


class Unresolved(ValueError):
    """The evidence does not justify a unique usable model."""


@dataclass(frozen=True, eq=False)
class Event:
    group: str
    command: int
    before: np.ndarray
    after: np.ndarray | None

    def __post_init__(self):
        _ref(self.group)
        if type(self.command) is not int or not 0 <= self.command < 64:
            raise ValueError("invalid intervention")
        object.__setattr__(self, "before", vector(self.before))
        if self.after is not None:
            object.__setattr__(self, "after", vector(self.after))

    @classmethod
    def read(cls, r: Receipt):
        return cls(r.group, r.request.port, r.request.state, r.estimate()[0])


def validate(events, controls, previous=()):
    if not events or type(controls) is not int or not 1 <= controls <= 64:
        raise ValueError("nonempty chronological sample and command alphabet required")
    seen = set(previous)
    last = None
    for e in events:
        if not isinstance(e, Event) or e.group in seen or e.command >= controls:
            raise ValueError("repeated specimen or foreign command")
        if last is not None and np.linalg.norm(last - e.before) > TOLERANCE:
            raise Unresolved("discontinuous")
        seen.add(e.group)
        last = e.after
    return frozenset(seen)


def direction(rows):
    if len(rows) < 2:
        raise Unresolved("weak_action")
    changes = np.stack(rows)
    # Opposite displacements describe the same writer. Orient by a sensor
    # coordinate, independently in every environment.
    _, _, vt = np.linalg.svd(changes, full_matrices=False)
    axis = vt[0]
    axis = axis if axis[np.argmax(abs(axis))] > 0 else -axis
    unit = changes / np.linalg.norm(changes, axis=1, keepdims=True)
    if np.min(abs(unit @ axis)) < 0.97:
        raise Unresolved("multiple_writes")
    return axis


def partition(axes):
    similar = abs(axes @ axes.T) >= 0.97
    groups = set()
    for row in similar:
        ids = tuple(map(int, np.flatnonzero(row)))
        if not np.all(similar[list(ids)] == row):
            raise Unresolved("ambiguous_group")
        if len(ids) > 3:
            raise Unresolved("too_many_writers")
        groups.add(ids)
    return tuple(sorted(groups))


@dataclass(frozen=True, eq=False)
class Mixture:
    groups: tuple[tuple[int, ...], ...]
    origin: np.ndarray
    loads: np.ndarray
    inverse: np.ndarray

    def encode(self, x):
        return ((x - self.origin) @ self.inverse > 0.5).astype(int)

    def decode(self, bits):
        return self.origin + np.asarray(bits) @ self.loads

    def read(self, x):
        bits = self.encode(x)
        if np.max(np.linalg.norm(self.decode(bits) - x, axis=-1)) > TOLERANCE:
            raise Unresolved("nonadditive")
        return bits


def separate(events, controls):
    validate(events, controls)
    changes = [[] for _ in range(controls)]
    for e in events:
        if e.after is not None:
            delta = e.after - e.before
            if np.linalg.norm(delta) > 2 * TOLERANCE:
                changes[e.command].append(delta)
    axes = np.stack([direction(rows) for rows in changes])
    groups = partition(axes)
    basis = axes[[g[0] for g in groups]]
    if np.linalg.svd(basis, compute_uv=False)[-1] < 0.15:
        raise Unresolved("singular_mixture")
    # Fit the dual basis on this prefix alone, allowing nonorthogonal displacements.
    x = np.stack([e.before for e in events])
    z = (x - x.mean(0)) @ np.linalg.pinv(basis)
    bits = (z > (z.max(0) + z.min(0)) / 2).astype(int)
    design = np.column_stack((np.ones(len(x)), bits))
    fit, _, rank, _ = np.linalg.lstsq(design, x, rcond=1e-6)
    if rank != len(groups) + 1:
        raise Unresolved("unexcited")
    loads = fit[1:]
    if np.linalg.svd(loads, compute_uv=False)[-1] < 2 * TOLERANCE:
        raise Unresolved("weak_mixture")
    chart = Mixture(
        groups, frozen(fit[0]), frozen(loads), frozen(np.linalg.pinv(loads))
    )
    chart.read(x)
    return chart


@dataclass(frozen=True, eq=False)
class Journal:
    chart: Mixture
    actions: tuple[int, ...]
    # Row t is observed before action t. The terminal row may be missing.
    bits: np.ndarray
    groups: frozenset[str]

    @classmethod
    def learn(cls, events, controls):
        chart = separate(events, controls)
        x = np.stack([e.before for e in events])
        last = events[-1].after
        if last is not None:
            x = np.vstack((x, last))
        bits = chart.read(x)
        owner = {a: i for i, g in enumerate(chart.groups) for a in g}
        for e, delta in zip(events, np.diff(bits, axis=0), strict=False):
            if np.any(np.delete(delta, owner[e.command])):
                raise Unresolved("cross_write")
        return cls(
            chart,
            tuple(e.command for e in events),
            np.frombuffer(bits.astype(np.int8).tobytes(), dtype=np.int8).reshape(
                bits.shape
            ),
            frozenset(e.group for e in events),
        )
