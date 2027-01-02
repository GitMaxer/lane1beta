"""Nonlinear structural equations with bounded feedback and selective clamps."""
from dataclasses import dataclass
import numpy as np
from .constitutive import DRIVE, Response
from .core import digest
from .decomposition import isolate
from .experimental import Gap, Setup, frozen
from .panels import Origin
from .temporal import rms

TOLERANCE = .02


def inputs(node):
    return tuple(i for i in range(3) if i != node)


def forcing(rows):
    """Known external drive. Both ports at 64 give the unbiased reference."""
    x = np.array([(i-64.)/64 for i, _, _ in rows])
    y = np.array([(j-64.)/64 for _, j, _ in rows])
    return DRIVE*np.column_stack((x, y, x*y))


@dataclass(frozen=True)
class Decoder:
    setup: Setup
    projections: tuple

    def decode(self, batch):
        if self.setup != batch.setup or batch.target is not None:
            raise ValueError("unexpected context or target")
        values = np.array([np.asarray(x)@w for x, w in zip(batch.views, self.projections)])
        if np.max(np.ptp(values, axis=0)) > .002:
            raise Gap("instrument_conflict", "independent_remeasurement")
        return values


def orient(batch):
    """A full clamp identifies the basis, not the law of any free node."""
    names = batch.setup.switches
    if (len(names) != 3 or len(batch.rows) < 16 or batch.target is not None or
            any(len(row[2]) != 3 for row in batch.rows)):
        raise ValueError("need a three-dimensional calibration")
    states = np.array([[dict(fix)[k] for k in names] for _, _, fix in batch.rows])
    if np.max(abs(states)) > 1 or np.linalg.cond(states) > 50:
        raise Gap("incomplete_calibration", "span_the_cube")
    space = isolate(batch.views)
    if space.rank != 3:
        raise Gap("incorrect_dimension", "check_channels")
    basis = space.project(batch)
    transform = np.linalg.lstsq(basis, states, rcond=1e-8)[0]
    decoder = Decoder(batch.setup, tuple(frozen(w@transform) for w in space.projection))
    if np.max(abs(decoder.decode(batch)-states)) > .002:
        raise Gap("failed_calibration", "recalibrate")
    return decoder


@dataclass(frozen=True)
class Feedback:
    operators: tuple

    def __post_init__(self):
        if (type(self.operators) is not tuple or len(self.operators) != 3
                or not all(isinstance(op, Response) for op in self.operators)):
            raise ValueError("three bounded response operators required")

    @property
    def edges(self):
        return tuple(sorted((inputs(j)[k], j) for j, op in enumerate(self.operators)
                            for k in op.parents))

    @property
    def components(self):
        """Mutually reachable nodes form recurrent components."""
        reach = np.eye(3, dtype=bool)
        for i, j in self.edges:
            reach[i, j] = True
        for k in range(3):
            reach |= reach[:, k, None] & reach[k, :]
        return tuple(sorted({tuple(np.flatnonzero(reach[i] & reach[:, i]).tolist())
                             for i in range(3)}))

    def advance(self, z, drive, mask, fixed, disabled=None):
        next_state = drive.copy()
        for j, op in enumerate(self.operators):
            if j != disabled:
                a, b = inputs(j)
                next_state[:, j] += op.predict(z[:, a], z[:, b])
        return np.where(mask, fixed, next_state)

    def simulate(self, setup, rows, *, initial=None, disabled=None):
        setup.subjects(rows)
        if disabled is not None and (type(disabled) is not int or disabled not in range(3)):
            raise ValueError("unknown mechanism")
        drive = forcing(rows)
        mask = np.zeros_like(drive, dtype=bool)
        fixed = np.zeros_like(drive)
        for i, (_, _, fix) in enumerate(rows):
            for name, value in fix:
                j = setup.switches.index(name)
                if abs(value) > 1:
                    raise ValueError("outside the certified cube")
                mask[i, j], fixed[i, j] = True, value
        if initial is None:
            z = fixed.copy()
            for _ in range(640):
                step = self.advance(z, drive, mask, fixed, disabled)
                if np.max(abs(step-z)) < 1e-11:
                    return step
                z = step
            raise Gap("no_convergence", "time_resolved_measurements")
        z = np.asarray(initial, dtype=float)
        if z.shape != (3,) or not np.isfinite(z).all() or np.max(abs(z)) > 1:
            raise ValueError("invalid initial state")
        history = []
        for i in range(len(rows)):
            z = self.advance(z[None, :], drive[i:i+1], mask[i:i+1], fixed[i:i+1], disabled)[0]
            history.append(z)
        return np.asarray(history)


@dataclass(frozen=True)
class Hypothesis:
    decoder: Decoder
    network: Feedback
    origin: Origin
    parents: tuple
    inherited: tuple

    @property
    def setup(self):
        return self.decoder.setup

    def audit(self, first, second):
        origin, errors = self.origin, []
        for stage, batch in enumerate((first, second)):
            if (len(batch.rows) < 8 or any(len(fix) != stage for _, _, fix in batch.rows)
                    or (stage and {p[2][0][0] for p in batch.rows} != set(self.setup.switches))):
                raise ValueError("need free and independently clamped audits")
            origin = origin.separate(batch.origin)
            values = self.decoder.decode(batch)
            expected = self.network.simulate(self.setup, batch.rows)
            errors.append(tuple(rms(x[:, j]-expected[:, j]) for x in values for j in range(3)))
        return Edition(self, origin, tuple(errors))


@dataclass(frozen=True)
class Edition:
    model: Hypothesis
    origin: Origin
    errors: tuple

    @property
    def passed(self):
        return len(self.errors) == 2 and all(len(e) == 3*len(self.model.setup.groups)
            and all(0 <= v <= TOLERANCE for v in e) for e in self.errors)

    @property
    def key(self):
        return digest(["feedback.18", vars(self.model.setup), self.model.decoder.projections,
                       [vars(o) for o in self.model.network.operators], self.model.parents,
                       self.model.inherited, self.errors, sorted(self.origin.groups),
                       sorted(self.origin.facts)])


def projected(network, setup, points, disabled=None):
    """Fixed scalar meter used for monitoring, separate from the decoded state."""
    from .experimental import setting
    rows = tuple(setting(x, y) for x, y in points)
    return network.simulate(setup, rows, disabled=disabled) @ np.array([1., -.8, 1.1])
