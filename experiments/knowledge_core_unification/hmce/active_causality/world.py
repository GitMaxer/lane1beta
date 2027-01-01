"""Evaluator-owned sandbox. No rule constants or future signals go to the planner."""

from hashlib import sha256
from itertools import product

import numpy as np

from ..discovery import frozen
from .native import scenes
from .observations import Reading, Receipt, Request

LEVELS = np.array(list(product(range(4), repeat=4)))
NAMES = ("idle", "spin", "erase", "merge", "reset", "switch", "fork", "latent")
SEEDS = tuple(range(1901, 1913))
NATIVE = (8311, 8317)


def sensors(folder, seed, kind):
    if kind == "synthetic":
        projection = np.linalg.qr(
            np.random.default_rng(seed + 300).normal(size=(64, 4))
        )[0].T
        return (LEVELS - 1.5) @ projection
    if kind not in ("pooled", "events") or seed not in NATIVE:
        raise ValueError("invalid native sensor")
    digest = sha256("\n".join(r["text"] for r in scenes()).encode()).hexdigest()
    with np.load(folder / f"causal-{seed}.npz", allow_pickle=False) as data:
        if data["seed"].item() != seed or data["receipt"].item() != digest:
            raise ValueError("unrelated native observations")
        return data[kind].astype(float)


def transform(name, x, side):
    y = x.copy()
    if name == "spin" or (name in ("switch", "fork", "latent") and side == 1):
        y[..., 0], y[..., 1] = 3 - x[..., 1], x[..., 0]
    elif name in ("erase", "switch"):
        y[..., 0] = 0
    elif name == "merge":
        y[..., 1] = x[..., 0]
        y[..., 3] = x[..., 2]
    elif name == "reset":
        y[...] = 0
    elif name in ("fork", "latent"):
        y = 3 - x
    elif name != "idle":
        raise ValueError("unknown mechanism")
    return y


class World:
    def __init__(self, seed, kind="synthetic", folder=None, *, rare=False):
        self.rare = rare
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.names = tuple(rng.permutation(NAMES).tolist())
        self.gates = rng.integers(3, size=len(NAMES))
        self.perm = [rng.permutation(4) for _ in NAMES]
        self.train, self.review, self.test = np.split(rng.permutation(256), [112, 176])
        raw = sensors(folder, seed, kind)
        if raw.shape != (256, 64) or not np.isfinite(raw).all():
            raise ValueError("invalid observation table")
        center = raw[self.train].mean(0)
        scale = np.sqrt(np.mean(np.sum((raw[self.train] - center) ** 2, axis=1)))
        self.state = frozen((raw - center) / scale)
        self.ids = {v.tobytes(): i for i, v in enumerate(self.state)}
        if len(self.ids) != len(self.state):
            raise ValueError("ambiguous initial specimen")
        self.wind = rng.normal(size=(len(NAMES), 64)) * 0.035
        self.used = set()
        self.switches = tuple(map(int, rng.permutation(3)))

    def step(self, port, indices, condition, hidden=None):
        name = self.names[port]
        if name == "latent" and hidden is None:
            raise ValueError("unobserved switch")
        side = hidden if name == "latent" else condition[self.gates[port]]
        p = self.perm[port]
        y = transform(name, LEVELS[indices][..., p], side)
        return y[..., np.argsort(p)] @ np.array([64, 16, 4, 1])

    def sample(self, q, group, *, audit=False):
        return self._sample(q, group, audit, False)

    def auxiliary(self, port, operable):
        """One disputed port in an extended sandbox. A separate set of controls."""

        def sample(q, group, *, audit=False):
            if q.port != 0:
                raise ValueError("one port under review")
            physical = Request(port, q.state, q.condition)
            r = self._sample(physical, "aux-" + group, audit, operable)
            return Receipt(group, q, r.readings)

        return sample

    def stream(self, q, group):
        return self._sample(q, group, False, False, live=True)

    def _sample(self, q, group, audit, operable, *, live=False):
        if (
            not isinstance(q, Request)
            or not 0 <= q.port < len(self.names)
            or group in self.used
        ):
            raise ValueError("unknown button or repeated specimen")
        idx = self.ids.get(q.state.tobytes())
        allowed = self.test if live else (self.review if audit else self.train)
        if idx is None or idx not in allowed:
            raise ValueError("state not in this experiment")
        self.used.add(group)
        # Exogenous draws depend on the independent specimen, never on a model
        # prediction. Both branches share the uncontrolled disturbance.
        seed = int.from_bytes(
            sha256(f"{self.seed}/{group}".encode()).digest()[:8], "big"
        )
        rng = np.random.default_rng(seed)
        hidden = (
            int(rng.choice([-1, 1]))
            if not self.rare
            else (-1 if rng.random() < 0.05 else 1)
        )
        if operable:
            hidden = q.condition[self.switches[0]]
        target = self.step(q.port, idx, q.condition, hidden=hidden)
        drift = self.wind[q.port] + rng.normal(size=64) * 0.021
        channels = []
        failed = rng.random() < 0.045
        corrupt = rng.random() < 0.22
        for i in range(3):
            faulty = failed or (i == 2 and corrupt)
            error = rng.normal(size=64) * (0.085 if faulty else 0.0012)
            r = Reading(
                f"sensor-{i}",
                self.state[target] + drift + error,
                q.state + drift + rng.normal(size=64) * 0.0012,
            )
            channels.extend([r] * (5 if i == 2 else 1))
        rng.shuffle(channels)
        return Receipt(group, q, tuple(channels))

    def truth_rank(self, port, condition):
        # Only evaluation has access to a complete physical transition table.
        after = LEVELS[self.step(port, np.arange(256), condition)]
        return int(np.linalg.matrix_rank(after - after.mean(0)))

    def request(self, port, index, condition):
        return Request(port, self.state[index], condition)
