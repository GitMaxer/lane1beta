"""Read the topic and the speaker's stance through independent projections."""

from dataclasses import dataclass

import numpy as np

from .geometry import STATES, Geometry, Proposal, events, rank
from .sensory import freeze


def moments(keys, cues, ordered):
    """Count and signed temporal moment of each recurring cortical event."""
    vectors, index, _, n = events(cues, False)
    # Detect only events supported across many independent source phrases.
    active = (vectors @ keys.T > 1 - 1e-6).astype(float)[index]
    out = np.add.reduceat(active, np.cumsum(n) - n, axis=0)
    if not ordered:
        return out
    pos = np.arange(len(index)) - np.repeat(np.cumsum(n) - n, n)
    time = 1 - 2 * pos / np.maximum(np.repeat(n - 1, n), 1)
    signed = np.add.reduceat(active * time[:, None], np.cumsum(n) - n, axis=0)
    return np.column_stack((out, signed))


@dataclass(frozen=True)
class ScopeMap:
    keys: np.ndarray
    weights: np.ndarray
    ordered: bool
    fit_groups: frozenset

    @classmethod
    def fit(cls, cues, state, frames, groups, *, ordered=True):
        state, frames, groups = map(np.asarray, (state, frames, groups))
        if (
            not len(cues)
            or any(t.shape != (len(cues),) for t in (state, frames, groups))
            or set(state) != set(range(STATES))
            or state.dtype.kind not in "iu"
        ):
            raise ValueError("invalid scope supervision")
        vectors, index, _, n = events(cues, False)
        present = np.zeros((len(n), len(vectors)), bool)
        present[np.repeat(np.arange(len(n)), n), index] = True
        keep = np.zeros(len(vectors), bool)
        for frame in np.unique(frames):
            for s in range(STATES):
                rows = (state == s) & (frames == frame)
                if len(set(groups[rows])) < 8 or len(set(groups[rows])) != rows.sum():
                    raise ValueError(
                        "need independent sources in every scope and frame"
                    )
                keep |= present[rows].mean(0) >= 0.75
        if not keep.any():
            raise ValueError("no repeatable scope signal")
        keys = freeze(vectors[keep])
        x = moments(keys, cues, ordered)
        target = np.eye(STATES)[state] - 1 / STATES
        coef = np.linalg.solve(
            x.T @ x + np.eye(x.shape[1]) * 0.05 * len(set(groups)), x.T @ target
        )
        return cls(keys, freeze(coef), ordered, frozenset(groups))

    def scores(self, cues):
        return moments(self.keys, cues, self.ordered) @ self.weights

    @property
    def parameter_bytes(self):
        return self.keys.nbytes + self.weights.nbytes


@dataclass(frozen=True)
class Reader:
    topics: Geometry
    stance: ScopeMap
    witnesses: tuple = ()

    def __post_init__(self):
        if self.witnesses:
            if len(self.witnesses) != 2:
                raise ValueError("expected two independent maps")
            a, b = self.witnesses
            if (
                a.fit_groups & b.fit_groups
                or a.fit_groups | b.fit_groups != self.topics.fit_groups
            ):
                raise ValueError("topic witnesses must partition training groups")

    def read(self, cues):
        x, _ = self.topics.scores(cues)
        y = self.stance.scores(cues)
        order, _, _ = rank(x)
        _, score, margin = rank(y)
        ok = (score >= 0.30) & (margin >= 0.20) & self.topics.select(x, y)
        for other in self.witnesses:
            alternate, _, sep = rank(other.scores(cues)[0])
            ok &= (sep > 1e-7) & (alternate[:, 0] == order[:, 0])
        return x, y, ok

    def propose(self, cue):
        a, b, ok = self.read([cue])
        return Proposal(a[0], b[0], bool(ok[0]))
