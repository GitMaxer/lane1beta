"""HKB-09: estimate the utility of further Mesh measurements from prefix errors.

The controller trains on leave-group-out losses. A live decision receives
eight measured blocks, never a future response or the unopened prefix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import name, require
from .mesh_attention import (
    BUDGET,
    MODES,
    MetabolicState,
    _Cursor,
    _delta,
    _direct,
    _frozen,
    _pack,
    _paired,
    _pin,
    _Policy,
    _Sensor,
    _standard_weights,
)
from .mesh_dynamics import relative, train
from .mesh_memory import Forecast, MeshMemory

VERSION = "hkb.mesh.error.v1"
ACTIONS = ("stop", "global", "variance")
FEATURES = (
    "hidden_error",
    "standard_error",
    "effect_disagreement",
    "motion_disagreement",
    "outlier",
    "leverage",
)


def _routes(policy):
    """Common eight probes, then one of two precompiled continuations."""
    order = []
    for _ in range(16):
        order.append(policy.choose(order, (), local=False))
    first = tuple(order[:8])
    energy = np.sum(policy.x**2, axis=(0, 2))
    variance = tuple(
        int(i) for i in np.argsort(-energy, kind="stable") if i not in first
    )
    return first, tuple(order), first + variance[:8]


@dataclass(frozen=True)
class _Sample:
    indices: list
    values: tuple


class _Model:
    """One shared sensor geometry, one withdrawal path, one contrast matrix."""

    def __init__(self, fit, withdrawal):
        self.policy = _Policy.fit(fit)
        self.effect = _frozen(_delta(fit[:, :, 2:]))
        self.withdrawal = withdrawal
        self.routes = _routes(self.policy)
        self.motion_energy = max(float(np.sum(self.policy.x**2) / len(fit)), 1e-12)
        self.effect_energy = max(
            float(np.sum((self.effect - self.effect.mean(0)) ** 2) / len(fit)), 1e-12
        )

    def decode(self, sample):
        p, w = self.policy.complete(sample.indices, sample.values)
        withdrawal = self.withdrawal.predict(p[None])[0]
        weights = _standard_weights(self.policy, sample)
        return np.stack((withdrawal + _direct(self.effect, weights), withdrawal)), w

    def features(self, sample):
        """Reciprocal masked reconstruction. Neither side gets its target as input."""
        idx = list(sample.indices)
        require(
            tuple(idx) == self.routes[0] and len(sample.values) == 8,
            "eight pilot blocks in the fitted order",
        )
        values = np.asarray(sample.values)
        require(values.shape == (8, 8) and np.isfinite(values).all(), "pilot values")
        scale = np.maximum(self.policy.x[:, idx].std(0), 1e-6)
        hidden = np.empty_like(values, dtype=float)
        effects, motions, leverage = [], [], []
        for offset in (0, 1):
            part = _Sample(sample.indices[offset::2], sample.values[offset::2])
            p, w = self.policy.complete(part.indices, part.values)
            prediction = _pack(p)
            other = slice(1 - offset, None, 2)
            hidden[other] = prediction[idx[other]]
            effects.append(_direct(self.effect, _standard_weights(self.policy, part)))
            motions.append(prediction)
            leverage.append(float(w @ w))
        residual = values - hidden
        z = (values - self.policy.center[idx]) / scale
        indicators = [
            np.sum(residual**2) / self.motion_energy,
            np.mean((residual / scale) ** 2),
            np.sum((effects[0] - effects[1]) ** 2) / self.effect_energy,
            np.sum((motions[0] - motions[1]) ** 2) / self.motion_energy,
            np.mean(np.maximum(np.abs(z) - 3.0, 0.0) ** 2),
            sum(leverage),
        ]
        return np.log1p(np.sqrt(indicators))


def _sample(prefix, route):
    """Training and offline controls only. Runtime uses the incremental cursor."""
    return _Sample(list(route), tuple(map(tuple, _pack(prefix)[list(route)])))


def _pilot(reader, outputs):
    """Use only the first eight blocks for addressing, even on an extension."""
    require(type(reader) is ErrorAttention and reader.current(), "current frozen reader")
    model = reader._model
    indices = list(model.routes[0])
    center = model.policy.center[indices]
    scale = np.maximum(model.policy.x[:, indices].std(0), 1e-6)
    keys, forecasts = [], []
    for out in outputs:
        require(
            type(out) is ErrorRead
            and out.status == "evaluated"
            and type(out.decision) is Decision
            and out.decision.action in ACTIONS,
            "incomplete pilot",
        )
        idx, values = zip(*out.measured, strict=True)
        require(
            list(idx[:8]) == indices
            and idx == model.routes[ACTIONS.index(out.decision.action)],
            "pilot mismatch",
        )
        keys.append(((np.asarray(values[:8]) - center) / scale).ravel())
        forecasts.append(model.decode(_Sample(list(idx), values))[0])
    return _frozen(np.stack(keys)), _frozen(np.stack(forecasts))


def _examples(fit, groups):
    """Fit-only counterfactual supervision, excluding the subject's entire group.

    Withdrawal uses a fixed history of zero in each fold. No full-memory
    hyperparameter, calibration score or order is copied to the folds.
    """
    g = np.asarray(groups)
    require(
        g.shape == (len(fit),) and 4 <= len(set(groups)) <= 32, "4 to 32 fit groups"
    )
    signals = np.empty((len(fit), len(FEATURES)))
    losses = np.empty((len(fit), len(ACTIONS)))
    for group in sorted(set(groups)):
        train_rows = fit[g != group]
        require(len(train_rows) >= 4, "insufficient out-of-group measurements")
        model = _Model(train_rows, train(train_rows[:, 1], history=0.0, rms=True))
        for i in np.flatnonzero(g == group):
            prefix, target = fit[i, 0, :2], fit[i, :, 2:]
            signals[i] = model.features(_sample(prefix, model.routes[0]))
            for j, route in enumerate(model.routes):
                pair, _ = model.decode(_sample(prefix, route))
                losses[i, j] = np.sum((pair - target) ** 2)
    return signals, losses


@dataclass(frozen=True)
class _Regressor:
    center: tuple
    scale: tuple
    intercept: tuple
    slopes: tuple

    @classmethod
    def fit(cls, signals, losses):
        center, scale = signals.mean(0), np.maximum(signals.std(0), 1e-4)
        x = np.clip((signals - center) / scale, -3.0, 3.0)
        # Predicted reduction relative to mean pilot squared loss in held-out groups.
        gains = (losses[:, :1] - losses[:, 1:]) / max(float(losses[:, 0].mean()), 1e-12)
        intercept = gains.mean(0)
        slopes = np.linalg.solve(
            x.T @ x + len(x) * np.eye(x.shape[1]), x.T @ (gains - intercept)
        )
        return cls(
            tuple(center), tuple(scale), tuple(intercept), tuple(map(tuple, slopes))
        )

    def predict(self, features):
        z = np.clip((features - self.center) / self.scale, -3.0, 3.0)
        return z @ self.slopes + self.intercept


def _fit_controller(fit, groups, model, cal_prefix):
    signals, losses = _examples(fit, groups)
    reg = _Regressor.fit(signals, losses)
    # Estimate a conservative spend threshold from calibration *prefixes*.
    # No test-set sorting or shared batch statistics at inference.
    errors = [
        _surprise(model.features(_sample(z, model.routes[0]))) for z in cal_prefix
    ]
    return reg, float(np.quantile(errors, 0.625))


def _surprise(features):
    return float((features[0] + features[1]) / 2)


@dataclass(frozen=True)
class Decision:
    action: str
    surprise: float
    threshold: float | None
    gains: tuple[float, float] | None


def _decide(features, reg, threshold):
    gains = reg.predict(features)
    best = int(np.argmax(gains))
    error = _surprise(features)
    action = ACTIONS[best + 1] if error > threshold and gains[best] > 0 else "stop"
    return Decision(action, error, threshold, tuple(map(float, gains)))


@dataclass(frozen=True)
class Gate:
    """Relative errors on independent calibration measurements."""

    model: float | None
    mean: float | None
    control: float | None

    @property
    def passed(self):
        return (all(x is not None and np.isfinite(x) and x >= 0
                    for x in (self.model, self.mean, self.control))
                and self.model < 0.95 * min(self.mean, self.control))


@dataclass(frozen=True)
class SignEnvelope:
    """Observed grouped maximum residual, NOT a calibrated coverage guarantee.

    A new true residual is not known to be contained. The geometric lower
    bound is valid only IF it is. Group rank n/(n+1) further requires
    exchangeability and does not qualify selective issued-only risk.
    """
    group_maxima: tuple
    samples: int

    @classmethod
    def observed(cls, predicted, truth, groups):
        require(predicted.shape == truth.shape and predicted.ndim == 3
                and len(predicted) == len(groups) and len(predicted) > 0
                and np.isfinite(predicted).all() and np.isfinite(truth).all(),
                "independent calibration pair residuals")
        norms = np.linalg.norm((predicted - truth).reshape(len(predicted), -1), axis=1)
        maxima = {}
        for g, n in zip(groups, norms, strict=True):
            g = name(g)
            maxima[g] = max(maxima.get(g, 0.), float(n))
        require(len(maxima) >= 2 and np.isfinite(norms).all(), "calibration group scope")
        return cls(tuple(sorted(maxima.items())), len(groups))

    @property
    def radius(self):
        return max(n for _, n in self.group_maxima)

    @property
    def groups(self):
        return len(self.group_maxima)

    def metadata(self):
        return dict(observed_radius=self.radius, group_maxima=self.group_maxima,
                    samples=self.samples, groups=self.groups,
                    exchangeable_marginal_rank_if_continuous=self.groups/(self.groups+1),
                    exchangeability_established=False, coverage_established=False)


def conditional_lower(predicted_effect, radius):
    """For ||true-predicted|| <= R, d·true >= ||d|| (||d||-R).

    Numerical floor matches mesh_benchmark._contrast. Conservative positive
    slack is applied by the caller; no inference that R contains a future.
    """
    v = np.asarray(predicted_effect)
    require(v.dtype.kind in "fiu" and v.size > 0 and np.isfinite(v).all()
            and type(radius) in (float, int) and radius >= 0 and np.isfinite(radius),
            "finite effect and observed residual radius")
    n = float(np.linalg.norm(v.astype(float, copy=False)))
    lower = n * (n - radius)
    require(np.isfinite(lower), "finite conditional lower bound")
    return lower


def conditional_positive(predicted_effect, radius):
    # Conservative numerical padding relative to the dot-product magnitude;
    # deliberately never admit equality or the existing sign floor.
    lower = conditional_lower(predicted_effect, radius)
    n = float(np.linalg.norm(np.asarray(predicted_effect, dtype=float)))
    pad = 16 * max(np.asarray(predicted_effect).size, 1) * np.finfo(float).eps * max(n*n, n*radius, 1.)
    return bool(lower > 1e-10 + pad)


def _qualify(model, reg, threshold, fit, cal, sustain, groups):
    """Check all fixed actions and the actual mixture, irrespective of test coverage."""
    outputs = []
    decisions = []
    targets = fit[:, :, 2:]
    truth = cal[:, :, 2:]
    for z in cal[:, 0, :2]:
        decisions.append(
            ACTIONS.index(
                _decide(
                    model.features(_sample(z, model.routes[0])), reg, threshold
                ).action
            )
        )
        row = []
        for route in model.routes:
            sample = _sample(z, route)
            pair, weights = model.decode(sample)
            p, _ = model.policy.complete(route, sample.values)
            baseline = sustain.predict(p[None])[0] - pair[1]
            row.append((pair, _direct(targets, weights), baseline))
        outputs.append(row)
    result, signs = {}, {}
    for j, key in enumerate((*ACTIONS, "policy")):
        selected = [
            row[d if key == "policy" else j]
            for row, d in zip(outputs, decisions, strict=True)
        ]
        pairs, direct, baseline = map(np.stack, zip(*selected, strict=True))
        for i, mode in enumerate(MODES):
            y = truth[:, i]
            result[key, mode] = Gate(
                relative(pairs[:, i], y),
                relative(targets[:, i].mean(0), y),
                relative(direct[:, i], y),
            )
        d = _delta(truth)
        result[key, "effect"] = Gate(
            relative(_delta(pairs), d),
            relative(model.effect.mean(0), d),
            relative(baseline, d),
        )
        signs[key] = SignEnvelope.observed(_delta(pairs), d, groups)
    return result, signs


@dataclass(frozen=True)
class ErrorRead:
    """Observed blocks, resource decision and separately qualified hypotheses."""

    status: str
    pin: str
    measured: tuple = ()
    decision: Decision | None = None
    forecasts: tuple[Forecast, ...] = ()


class ErrorAttention:
    """Single-writer HKB-09 reader compiled from a pinned, paired MeshMemory."""

    def __init__(
        self, memory, owner, cut, *, expected, conditional_sign=False, policy_only=False
    ):
        require(type(memory) is MeshMemory and type(conditional_sign) is bool,
                "physical memory and explicit experimental sign guard")
        fit, cal = _paired(memory, owner, cut, expected)
        rows = memory.snapshot(owner, MODES[0], cut, expected=expected)
        groups = [w.group for w in rows if w.partition == "fit"]
        cal_groups = [w.group for w in rows if w.partition == "cal"]
        require(type(policy_only) is bool and (not policy_only or conditional_sign),
                "policy radius requires explicit sign guard")
        self._profile = None  # HKB-13 may bind a separately verified fixed route.
        self._sign_guard = conditional_sign
        self._policy_only = policy_only
        self._memory = memory
        self._generation = expected
        self._owner, self._cut = name(owner), cut
        self._status = {k: memory.channel(k).status for k in MODES}
        self._model = _Model(fit, memory.channel("withdraw").path)
        self._reg, self._threshold = _fit_controller(
            fit, groups, self._model, cal[:, 0, :2]
        )
        self._gates, self._signs = _qualify(
            self._model, self._reg, self._threshold, fit, cal,
            memory.channel("sustain").path, cal_groups,
        )
        self._evidence = self._derived_digest()
        require(self.current(), "concurrent revision")

    def _derived_digest(self):
        # Bind fitted arrays and the actual calibration admission policy, not
        # merely the source generation and routing-regressor parameters.
        from hashlib import sha256
        def array(a):
            z = np.asarray(a)
            return [z.shape, z.dtype.str, sha256(z.tobytes(order="C")).hexdigest()]
        m, p = self._model, self._model.policy
        version = VERSION + ".policy-radius" if self._policy_only else VERSION
        if self._profile is not None:
            version = [version, self._profile.receipt()]
        return _pin([version, self._generation, self._owner, self._cut,
                     self._sign_guard, sorted(self._status.items()),
                     m.routes, m.motion_energy, m.effect_energy,
                     array(p.center), array(p.x), array(p.response), p.ridge,
                     array(m.effect), m.withdrawal.digest,
                     self._threshold, vars(self._reg),
                     [(k, vars(v)) for k,v in sorted(self._gates.items())],
                     [(k, vars(v)) for k,v in sorted(self._signs.items())]])

    def current(self):
        try:
            if self._memory.generation != self._generation or self._derived_digest() != self._evidence:
                return False
            for mode in MODES:
                self._memory.snapshot(
                    self._owner, mode, self._cut, expected=self._generation
                )
            return self._generation == self._memory.generation
        except (ValueError, AttributeError, TypeError, KeyError):
            return False

    def calibration(self, action, mode):
        return self._gates[action, mode]

    def sign_envelope(self, action):
        return self._signs[action]

    def observed_radius(self, action):
        if self._policy_only:
            return self._signs["policy"].radius
        return max(self._signs[action].radius, self._signs["policy"].radius)

    def permits_direction(self, effect, action):
        radius = self.observed_radius(action)
        if self._policy_only:
            # Exact preregistered rule. Wave19 keeps its additional numerical pad.
            return conditional_lower(effect, radius) > 1e-10
        return conditional_positive(effect, radius)

    def capture(self, owner, cut, prefix, source, *, expected):
        require(expected == self._generation and self.current(), "stale controller")
        require(
            owner == self._owner and type(cut) is int and cut == self._cut,
            "wrong physical window",
        )
        sensor = _Sensor(prefix)
        return _Session(
            self, sensor, _pin([self._evidence, name(source), sensor.receipt])
        )

    def _infer(self, cursor, decision, pin):
        pair, _ = self._model.decode(cursor)
        evidence = _pin([self._evidence, pin, cursor.indices, decision.action])

        def allowed(mode):
            return all(
                self.calibration(key, mode).passed
                for key in (decision.action, "policy")
            )

        withdrawal_ok = self._status["withdraw"] == "qualified" and allowed("withdraw")
        for i, mode in enumerate(MODES):
            status = self._status[mode]
            if status == "qualified":
                if not allowed(mode):
                    status = "partial_calibration_refusal"
                elif mode == "sustain" and not (withdrawal_ok and allowed("effect")):
                    status = "paired_calibration_refusal"
                elif (mode == "sustain" and self._sign_guard
                        and not self.permits_direction(pair[0]-pair[1], decision.action)):
                    status = "conditional_direction_refusal"
                else:
                    status = "inferred"
            frames = (
                tuple(tuple(map(float, row)) for row in pair[i])
                if status == "inferred"
                else ()
            )
            yield Forecast(status, self._generation, mode, evidence, frames)


class _Session:
    """Pause only when the chosen continuation cannot be funded. No partial guess."""

    def __init__(self, reader, sensor, pin):
        self._reader = reader
        self._pin = pin
        self._cursor = _Cursor(sensor)
        self._decision = None
        self._result = None

    @property
    def pin(self):
        return self._pin

    def advance(self, state, *, expected_pin):
        require(
            type(state) is MetabolicState
            and all(
                type(x) in (float, int) and 0 <= x <= 1
                for x in (state.atp_reserve, state.ado_burden)
            ),
            "explicit metabolic state",
        )
        reader, c = self._reader, self._cursor
        if not reader.current():
            return ErrorRead("stale", self.pin)
        if type(expected_pin) is not str or expected_pin != self.pin:
            return ErrorRead("wrong_observation", self.pin)
        limit = BUDGET[state.ceiling()]
        if not limit or len(c.indices) > limit:
            return ErrorRead("deferred", self.pin)
        if self._result is not None:
            return self._result
        model = reader._model
        if self._decision is None:
            c.advance(model.policy, 8, order=model.routes[0])
            features = model.features(c)
            if reader._profile is None:
                self._decision = _decide(features, reader._reg, reader._threshold)
            else:
                self._decision = reader._profile.decision(features)
        route = model.routes[ACTIONS.index(self._decision.action)]
        ready = len(route) <= limit
        if ready:
            c.advance(model.policy, len(route), order=route)
        forecasts = tuple(reader._infer(c, self._decision, self.pin)) if ready else ()
        if not reader.current():
            return ErrorRead("stale", self.pin)
        result = ErrorRead(
            "evaluated" if ready else "pending",
            self.pin,
            tuple(zip(c.indices, c.values, strict=True)),
            self._decision,
            forecasts,
        )
        if ready:
            self._result = result
        return result
