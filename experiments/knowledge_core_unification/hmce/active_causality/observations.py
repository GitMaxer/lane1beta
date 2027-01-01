"""Public part of the twin experiment. A specimen can be used only once."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..discovery import frozen
from ..schema import _ref

CONDITIONS = tuple(product((-1, 1), repeat=3))


def vector(x):
    a = np.asarray(x)
    if (
        a.shape != (64,)
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
        or np.max(np.abs(a)) > 1e6
    ):
        raise ValueError("expected finite 64D signal, including a possible zero")
    return frozen(a)


@dataclass(frozen=True, eq=False)
class Request:
    port: int
    state: np.ndarray
    condition: tuple

    def __post_init__(self):
        if type(self.port) is not int or not 0 <= self.port < 64:
            raise ValueError("invalid action channel")
        if (
            type(self.condition) is not tuple
            or any(type(i) is not int for i in self.condition)
            or self.condition not in CONDITIONS
        ):
            raise ValueError("expected three observed signs")
        object.__setattr__(self, "state", vector(self.state))

    @property
    def key(self):
        return self.port, self.state.tobytes(), self.condition


@dataclass(frozen=True, eq=False)
class Reading:
    lineage: str
    treated: np.ndarray
    omitted: np.ndarray

    def __post_init__(self):
        _ref(self.lineage)
        for k in ("treated", "omitted"):
            object.__setattr__(self, k, vector(getattr(self, k)))


@dataclass(frozen=True, eq=False)
class Receipt:
    group: str
    request: Request
    readings: tuple[Reading, ...]

    def __post_init__(self):
        _ref(self.group)
        if (
            type(self.request) is not Request
            or type(self.readings) is not tuple
            or not 1 <= len(self.readings) <= 32
            or any(type(x) is not Reading for x in self.readings)
        ):
            raise ValueError("one intervention with bounded sensor reports required")

    def estimate(self, *, mode="paired"):
        """One vote per lineage. Discard inconsistent copies, never choose by outcome label."""
        if mode not in ("paired", "copies", "treated"):
            raise ValueError("unknown sensor treatment")
        groups = {}
        for i, row in enumerate(self.readings):
            key = i if mode == "copies" else row.lineage
            v = (
                row.treated
                if mode == "treated"
                else self.request.state + (row.treated - row.omitted)
            )
            if key in groups and (
                groups[key] is None or not np.array_equal(groups[key], v)
            ):
                groups[key] = None
            else:
                groups[key] = v
        good = [v for v in groups.values() if v is not None]
        if len(good) < 2:
            return None, True
        data = np.stack(good)
        close = np.linalg.norm(data[:, None] - data[None, :], axis=2) < 0.06
        conflict = not close.all() or len(good) < len(groups)
        # A star-shaped neighborhood is not a consensus: its far ends
        # can disagree by almost twice the declared tolerance. Require a
        # unique mutually compatible strict majority, independent of order.
        candidates = set()
        for row in close:
            idx = tuple(np.flatnonzero(row))
            if 2 * len(idx) > len(groups) and close[np.ix_(idx, idx)].all():
                candidates.add(idx)
        if len(candidates) != 1:
            return None, True
        idx = next(iter(candidates))
        return frozen(data[list(idx)].mean(0)), conflict
