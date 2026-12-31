"""HKB-08. Budgeted conditional sensing for paired HKB-07 hypotheses.

Two measured prefix frames, 64 physical blocks, two known interventions.
The numerical policy sees only the blocks acquired so far and fit statistics.
No future observation, source identity or text is a numerical query feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ..hmce.vsa2_projector.resonant_binding import MetabolicState
from .contract import encode, name, require
from .mesh_dynamics import matrix, relative
from .mesh_memory import Forecast, MeshMemory

VERSION = "hkb.mesh.attention.v1"
BLOCKS = 64
MODES = ("sustain", "withdraw")
BUDGET = {0: 0, 256: 8, 512: 16}


def _pin(value):
    return sha256(encode(value)).hexdigest()


def _pack(prefix):
    """Frame-major (..., 2, 256) to block-major (..., 64, 8)."""
    return (
        prefix.reshape(*prefix.shape[:-2], 2, BLOCKS, 4)
        .swapaxes(-3, -2)
        .reshape(*prefix.shape[:-2], BLOCKS, 8)
    )


def _unpack(blocks):
    return blocks.reshape(BLOCKS, 2, 4).transpose(1, 0, 2).reshape(2, 256)


def _gram(target):
    a = target.reshape(len(target), -1)
    a = a - a.mean(0)
    return (a @ a.T) / max(float(np.sum(a * a)), 1e-12)


def _frozen(a):
    return np.frombuffer(np.ascontiguousarray(a, dtype="<f8").tobytes(), "<f8").reshape(
        a.shape
    )


class _Policy:
    """Supervised sequential design. All fitted arrays are read-only.

    The response Gram splits the objective between common motion and the
    much smaller effect of stopping stimulation. No response lookup at read.
    """

    def __init__(self, x, response):
        self.center = _frozen(x.mean(0))
        self.x = _frozen(x - self.center)
        self.response = _frozen(response)
        self.ridge = 1e-8 + 0.5 * float(np.sum(self.x**2)) / (len(x) * BLOCKS)

    @classmethod
    def fit(cls, fit):
        common = fit[:, :, 2:].mean(1)
        effect = fit[:, 0, 2:] - fit[:, 1, 2:]
        return cls(_pack(fit[:, 0, :2]), 0.8 * _gram(common) + 0.2 * _gram(effect))

    def choose(self, seen, values, *, local=True):
        """Trace reduction from each unopened block under a local linear model."""
        n = len(self.x)
        idx = list(seen)
        design = self.x[:, idx].reshape(n, -1)
        w = np.ones(n)
        if local and idx:
            observed = (np.asarray(values) - self.center[idx]).ravel()
            distance = np.sum((design - observed) ** 2, axis=1)
            kernel = np.exp(
                -2 * (distance - distance.min()) / max(np.median(distance), 1e-12)
            )
            w = 0.35 + 0.65 * kernel / kernel.mean()
        # Prior in sample space, conditioned on noisy measurements. Center
        # after inversion using a rank-one update for an unpenalized mean.
        precision = np.diag(1 / w) + (design @ design.T) / self.ridge
        cov = np.linalg.solve(precision, np.eye(n))
        mass = cov.sum(1)
        cov -= np.outer(mass, mass) / mass.sum()
        candidates = np.setdiff1d(np.arange(BLOCKS), idx).astype(int)
        x = self.x[:, candidates].transpose(1, 0, 2)
        projected = cov @ x
        noise = x.transpose(0, 2, 1) @ projected + self.ridge * np.eye(8)
        cross = projected.transpose(0, 2, 1) @ self.response @ projected
        gain = np.trace(np.linalg.solve(noise, cross), axis1=1, axis2=2)
        return int(candidates[gain.argmax()])

    def complete(self, seen, values):
        """Dual ridge completion with exact replacement of measured values."""
        idx = list(seen)
        x = self.x[:, idx].reshape(len(self.x), -1)
        residual = (np.asarray(values) - self.center[idx]).ravel()
        gram = x @ x.T
        penalty = 1e-8 + 0.25 * np.trace(gram) / len(x)
        coeff = np.linalg.solve(gram + penalty * np.eye(len(x)), x @ residual)
        blocks = self.center + np.tensordot(coeff, self.x, axes=1)
        blocks[idx] = values
        return _unpack(blocks), coeff


class _Sensor:
    """Immutable ingress snapshot. Only the sensor owns the unread values."""

    def __init__(self, prefix):
        a = matrix(prefix, 2)
        require(a.shape == (2, 256), "two measured 256D frames")
        self._data = _frozen(_pack(a))
        self.receipt = sha256(self._data.tobytes()).hexdigest()

    def measure(self, index):
        return tuple(map(float, self._data[index]))


class _Cursor:
    """Process-local continuation. No external prefix or block injection on resume."""

    def __init__(self, sensor):
        self._sensor = sensor
        self.indices = []
        self.values = []

    def advance(self, policy, budget, *, order=None, local=True):
        require(type(budget) is int and 1 <= budget <= BLOCKS, "block budget")
        while len(self.indices) < budget:
            i = (
                int(order[len(self.indices)])
                if order is not None
                else policy.choose(self.indices, self.values, local=local)
            )
            require(
                0 <= i < BLOCKS and i not in self.indices, "repeated or invalid block"
            )
            self.values.append(self._sensor.measure(i))
            self.indices.append(i)

    def decode(self, policy, paths):
        prefix, weights = policy.complete(self.indices, self.values)
        return np.stack([path.predict(prefix[None])[0] for path in paths]), weights


def _paired(memory, owner, cut, expected):
    channels = [memory.snapshot(owner, k, cut, expected=expected) for k in MODES]
    require(len(channels[0]) == len(channels[1]), "unpaired interventions")
    parts = {"fit": [], "cal": []}
    seen = set()
    for a, b in zip(*channels, strict=True):
        require(
            a.shape == b.shape == (7, 256)
            and (a.source, a.partition, a.group) == (b.source, b.partition, b.group)
            and np.array_equal(a.array()[:2], b.array()[:2]),
            "incompatible paired evidence",
        )
        prefix = a.array()[:2]
        receipt = np.where(prefix == 0.0, 0.0, prefix).tobytes()
        require(receipt not in seen, "duplicate prefix")
        seen.add(receipt)
        parts[a.partition].append(np.stack([a.array(), b.array()]))
    require(
        all(memory.channel(k).path is not None for k in MODES),
        "insufficient paired motion",
    )
    return np.stack(parts["fit"]), np.stack(parts["cal"])


def _direct(fit_targets, weights):
    """Identical mask and ridge as completion, but regressing directly to the future."""
    mean = fit_targets.mean(0)
    return mean + np.tensordot(weights, fit_targets - mean, axes=1)


def _standard_weights(policy, cursor, *, clip=True):
    """Treat small common signals separately from high-variance changes."""
    idx = cursor.indices
    raw = policy.x[:, idx].reshape(len(policy.x), -1)
    scale = np.maximum(raw.std(0), 1e-6)
    x = raw / scale
    h = (np.asarray(cursor.values) - policy.center[idx]).ravel() / scale
    if clip:
        h = np.clip(h, -3.0, 3.0)
    gram = x @ x.T
    penalty = 1e-8 + 0.05 * np.trace(gram) / len(x)
    return np.linalg.solve(gram + penalty * np.eye(len(x)), x @ h)


def _delta(panel):
    return panel[:, 0] - panel[:, 1]


def _compose(pair, effect, weights):
    """Hold the HKB-07 withdrawal forecast fixed and predict the paired difference."""
    return np.stack((pair[1] + _direct(effect, weights), pair[1]))


@dataclass(frozen=True)
class Calibration:
    error: float | None
    mean: float | None
    direct: float | None

    @property
    def passed(self):
        return self.error is not None and self.error < 0.95 * min(
            self.mean, self.direct
        )


def _calibrate(policy, paths, fit, cal, effect):
    targets = fit[:, :, 2:]
    truth = cal[:, :, 2:]
    cursors = [_Cursor(_Sensor(a[0, :2])) for a in cal]
    stats = {}
    for budget in (8, 16):
        inferred, direct, original = [], [], []
        for cursor in cursors:
            cursor.advance(policy, budget)
            pair, weights = cursor.decode(policy, paths)
            if effect is not None:
                original.append(pair)
                pair = _compose(pair, effect, _standard_weights(policy, cursor))
            inferred.append(pair)
            direct.append(_direct(targets, weights))
        if effect is not None:
            target = _delta(truth)
            stats[budget, "effect"] = Calibration(
                relative(_delta(np.stack(inferred)), target),
                relative(effect.mean(0), target),
                relative(_delta(np.stack(original)), target),
            )
        for i, mode in enumerate(MODES):
            y = truth[:, i]
            stats[budget, mode] = Calibration(
                relative(np.stack(inferred)[:, i], y),
                relative(targets[:, i].mean(0), y),
                relative(np.stack(direct)[:, i], y),
            )
    return stats


@dataclass(frozen=True)
class Read:
    """Only entries in measured are observations. Predictions are revocable hypotheses."""

    status: str
    pin: str
    measured: tuple = ()
    forecasts: tuple[Forecast, ...] = ()


class MeshAttention:
    """Derived reader for one single-writer memory generation, outside Flat."""

    def __init__(self, memory, owner, cut, *, expected, paired=False):
        require(
            type(memory) is MeshMemory and type(paired) is bool,
            "physical memory and paired mode",
        )
        fit, cal = _paired(memory, owner, cut, expected)
        self._memory = memory
        self._owner = name(owner)
        self._cut = cut
        self._generation = expected
        self._paths = tuple(memory.channel(k).path for k in MODES)
        self._status = {k: memory.channel(k).status for k in MODES}
        self._policy = _Policy.fit(fit)
        self._effect = _frozen(_delta(fit[:, :, 2:])) if paired else None
        self._scores = _calibrate(self._policy, self._paths, fit, cal, self._effect)
        self._evidence = _pin(
            [VERSION, expected, paired, [memory.channel(k).evidence for k in MODES]]
        )
        require(self.current(), "concurrent revision")

    def current(self):
        # A retained generation ID alone does not detect changed source rows
        # or paths. Recheck the existing memory seal and both evidence sets
        # before admitting (or resuming) a measurement.
        try:
            if self._memory.generation != self._generation:
                return False
            for mode in MODES:
                self._memory.snapshot(self._owner, mode, self._cut,
                                      expected=self._generation)
            return self._memory.generation == self._generation
        except (AttributeError, TypeError, ValueError):
            return False

    def calibration(self, budget, mode):
        return self._scores[budget, mode]

    def allocation(self):
        p = self._policy
        extra = 0 if self._effect is None else self._effect.nbytes
        return p.center.nbytes + p.x.nbytes + p.response.nbytes + extra

    def capture(self, owner, cut, prefix, source, *, expected):
        require(self.current() and expected == self._generation, "stale attention")
        require(
            owner == self._owner and type(cut) is int and cut == self._cut,
            "wrong physical window",
        )
        sensor = _Sensor(prefix)
        pin = _pin([self._evidence, name(source), sensor.receipt])
        return _Session(self, sensor, pin)

    def _infer(self, cursor, pin):
        frames, _ = cursor.decode(self._policy, self._paths)
        budget = len(cursor.indices)
        if self._effect is not None:
            frames = _compose(
                frames, self._effect, _standard_weights(self._policy, cursor)
            )
        evidence = _pin([self._evidence, pin, cursor.indices])
        for i, mode in enumerate(MODES):
            status = self._status[mode]
            if status == "qualified":
                status = (
                    "inferred"
                    if self.calibration(budget, mode).passed
                    else "partial_calibration_refusal"
                )
                if (
                    self._effect is not None
                    and mode == "sustain"
                    and not (
                        self._status["withdraw"] == "qualified"
                        and self.calibration(budget, "withdraw").passed
                        and self.calibration(budget, "effect").passed
                    )
                ):
                    status = "paired_calibration_refusal"
            result = (
                tuple(tuple(map(float, row)) for row in frames[i])
                if status == "inferred"
                else ()
            )
            yield Forecast(status, self._generation, mode, evidence, result)


class _Session:
    """Keep the original reader and sensor. A ceiling bounds total, not incremental work."""

    def __init__(self, reader, sensor, pin):
        self._reader = reader
        self._cursor = _Cursor(sensor)
        self._pin = pin

    @property
    def pin(self):
        return self._pin

    def advance(self, state, *, expected_pin):
        require(type(state) is MetabolicState
                and all(type(x) in (float, int) and 0 <= x <= 1
                        for x in (state.atp_reserve, state.ado_burden)),
                "explicit metabolic state")
        r, c = self._reader, self._cursor
        if not r.current():
            return Read("stale", self.pin)
        if type(expected_pin) is not str or expected_pin != self.pin:
            return Read("wrong_observation", self.pin)
        limit = BUDGET[state.ceiling()]
        if not limit or len(c.indices) > limit:
            return Read("deferred", self.pin)
        c.advance(r._policy, limit)
        predictions = tuple(r._infer(c, self.pin))
        if not r.current():
            return Read("stale", self.pin)
        return Read(
            "evaluated",
            self.pin,
            tuple(zip(c.indices, c.values, strict=True)),
            predictions,
        )
