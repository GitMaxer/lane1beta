"""HKB-13. A fixed low-rank readout and a revisable local error field.

The learned readout depends on tuning witnesses, not the current contents
of the episodic store. Each support explains only the remaining innovation.
The calibrated base retains its veto. Proposals are never executable facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .contract import encode, require
from .mesh_accumulation import AccumulatingMemory
from .mesh_admission import _verification
from .mesh_attention import MODES, MetabolicState, _delta, _frozen, _pin
from .mesh_dynamics import relative
from .mesh_error import ErrorRead, Gate, _pilot
from .mesh_memory import Forecast
from .mesh_selectivity import _tuning_panel

VERSION = "hkb.mesh.retention.v1"
RANK = 4
RIDGE = 0.001
RADIUS = 2.0
BACKGROUND = 8.0


def _features(keys, base):
    return keys, _delta(base).reshape(len(keys), -1), base[:, 1].reshape(len(keys), -1)


def _rms(rows):
    return max(float(np.linalg.norm(rows - rows.mean(0)) / np.sqrt(len(rows))), 1e-12)


@dataclass(frozen=True)
class _Prior:
    projection: np.ndarray
    offset: np.ndarray
    basis: np.ndarray
    pilot_scale: float
    code_scale: float
    bound: float

    @classmethod
    def fit(cls, keys, base, residual):
        """Regress four principal residual coordinates. Fold input centering
        and separate block scales into the map. Retain no tuning rows.
        """
        blocks = _features(keys, base)
        scale = np.concatenate([np.full(x.shape[1], _rms(x)) for x in blocks])
        raw = np.column_stack(blocks)
        center = raw.mean(axis=0)
        x = (raw - center) / scale
        target = residual.reshape(len(keys), -1)
        _, _, vt = np.linalg.svd(target, full_matrices=False)
        basis = vt[:RANK].copy()
        # Fix arbitrary SVD signs for deterministic reassembly on this runtime.
        sign = basis[np.arange(len(basis)), np.argmax(abs(basis), axis=1)]
        basis[sign < 0] *= -1
        codes = target @ basis.T
        kernel = x @ x.T + len(x) * RIDGE * np.eye(len(x))
        beta = x.T @ np.linalg.solve(kernel, codes - codes.mean(0))
        projection = beta / scale[:, None]
        offset = codes.mean(0) - center @ projection
        bound = float(np.max(np.linalg.norm(target, axis=1)))
        require(
            np.isfinite(projection).all()
            and np.isfinite(offset).all()
            and np.isfinite(bound),
            "nonfinite readout",
        )
        return cls(
            _frozen(projection),
            _frozen(offset),
            _frozen(basis),
            float(scale[0]),
            _rms(codes),
            bound,
        )

    def code(self, keys, base):
        values = np.column_stack(_features(keys, base)) @ self.projection + self.offset
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        require(np.isfinite(norm).all(), "nonfinite residual prediction")
        return values * np.minimum(1.0, self.bound / np.maximum(norm, 1e-12))

    def seal(self):
        h = sha256(
            encode(
                [VERSION, RANK, RIDGE, self.pilot_scale, self.code_scale, self.bound]
            )
        )
        for a in (self.projection, self.offset, self.basis):
            h.update(encode([a.dtype.str, a.shape]))
            h.update(a.tobytes())
        return h.hexdigest()


def _weights(distance):
    """Modified Shepard interpolation with a zero-innovation background.

    Rescale before division. On a unique measured site the corresponding
    weight is exactly one, independent of all later neighbouring insertions.
    """
    require(np.isfinite(distance).all() and (distance >= 0).all(), "invalid distance")
    at = distance == 0
    require((at.sum(axis=1) <= 1).all(), "ambiguous address")
    minimum = np.minimum(1.0, distance.min(axis=1, keepdims=True))
    relative_distance = np.divide(
        minimum, distance, out=np.zeros_like(distance), where=~at
    )
    weights = (np.maximum(RADIUS - distance, 0.0) * relative_distance) ** 2
    weights[at] = 1.0
    return weights / (BACKGROUND * minimum**2 + weights.sum(axis=1, keepdims=True))


def _open(reader, prefixes, sources):
    """Reconstruct from the actual route, never supplied keys or predictions."""
    outputs = []
    for z, s in zip(prefixes, sources, strict=True):
        session = reader.capture(
            reader._owner, reader._cut, z, s.source, expected=reader._generation
        )
        outputs.append(
            session.advance(MetabolicState(1.0, 0.0), expected_pin=session.pin)
        )
    return _pilot(reader, outputs)


def _support_codes(memory, prior, rows):
    state = memory._state
    require(
        type(rows) is tuple and len(rows) == 2 * len(state.sources), "support count"
    )
    pairs = [memory._measure(a, b) for a, b in zip(rows[::2], rows[1::2], strict=True)]
    pairs.sort(key=lambda t: t[0].source)
    require(
        tuple(s for s, _, _ in pairs) == state.sources, "different support evidence"
    )
    keys, base = _open(memory._reader, [z for _, z, _ in pairs], state.sources)
    require(
        np.array_equal(keys, state.keys)
        and np.array_equal(
            np.stack([v for _, _, v in pairs]) - _delta(base), state.errors
        ),
        "different stored residuals",
    )
    return _frozen(
        np.vstack(
            [prior.code(k[None], b[None]) for k, b in zip(keys, base, strict=True)]
        )
    )


@dataclass(frozen=True)
class RetainedRead:
    status: str
    generation: str
    base: ErrorRead | None = None
    local_mass: float | None = None
    proposal: Forecast | None = None


class RetainedReader:
    """Single-writer diagnostic, bound to one exact revision of M.

    Rebuilds require the physical archive. Neither that archive nor any
    held response is retained as a fallback table. Read access is session-only.
    """

    def __init__(self, memory, anchors, tuning, verification, *, expected):
        require(
            type(memory) is AccumulatingMemory
            and memory.current()
            and expected == memory.generation
            and memory._state.sources
            and memory._reader._profile is not None,
            "verified memory required",
        )
        verified = self._verified_panel(memory, verification)
        keys, base, residual, _, receipt = _tuning_panel(memory, tuning)
        prior = _Prior.fit(keys, base, residual)
        codes = _support_codes(memory, prior, anchors)
        self._bind(memory, prior, codes, receipt, verified, expected)

    @staticmethod
    def _verified_panel(memory, verification):
        reader = memory._reader
        sources, panel = _verification(reader, verification)
        require(sources == reader._profile.verified, "different verification evidence")
        return sources, panel

    def _bind(self, memory, prior, codes, receipt, verified, expected):
        """Finish a cold or incremental build with exactly the same admission test."""
        self._memory = memory
        self._version = expected
        self._prior, self._codes, self._tuning = prior, codes, receipt
        reader = memory._reader
        sources, panel = verified
        # One fixed test for the proposed correction. A failed check
        # can only withhold it. No model selection or refit follows.
        pilots, raw = _open(reader, panel[:, 0, :2], sources)
        pred = self._predict(pilots, raw)[0]
        truth = panel[:, :, 2:]
        self._checks = tuple(
            Gate(relative(guess, actual), gate.mean, gate.control)
            for mode, guess, actual in (
                ("sustain", pred[:, 0], truth[:, 0]),
                ("effect", _delta(pred), _delta(truth)),
            )
            for gate in (reader.calibration("policy", mode),)
        )
        self._generation = self._seal()
        require(self.current(), "concurrent revision")

    @property
    def generation(self):
        return self._generation

    @property
    def correction_passed(self):
        return all(g.passed for g in self._checks)

    def _seal(self):
        return _pin(
            [
                VERSION,
                RADIUS,
                BACKGROUND,
                self._version,
                self._tuning,
                self._prior.seal(),
                self._codes.dtype.str,
                self._codes.shape,
                sha256(self._codes.tobytes()).hexdigest(),
                [vars(g) for g in self._checks],
            ]
        )

    def current(self):
        try:
            return (
                self._version == self._memory.generation
                and self._memory.current()
                and self.generation == self._seal()
            )
        except (ValueError, TypeError, AttributeError):
            return False

    def _predict(self, keys, base):
        """Pre-admission diagnostic. Use identical arithmetic for each isolated read."""
        prior, state = self._prior, self._memory._state
        codes = np.vstack(
            [prior.code(k[None], b[None]) for k, b in zip(keys, base, strict=True)]
        )
        dk = np.linalg.norm(keys[:, None] - state.keys, axis=2) / prior.pilot_scale
        dc = np.linalg.norm(codes[:, None] - self._codes, axis=2) / prior.code_scale
        weights = _weights(np.hypot(dk, dc))
        errors = state.errors.reshape(len(self._codes), -1)
        innovation = errors - self._codes @ prior.basis
        learned = codes @ prior.basis
        delta = learned + weights @ innovation
        require(np.isfinite(delta).all(), "nonfinite update")
        pred, global_only = base.copy(), base.copy()
        pred[:, 0] += delta.reshape(pred[:, 0].shape)
        global_only[:, 0] += learned.reshape(pred[:, 0].shape)
        return pred, global_only, weights

    def capture(self, owner, cut, prefix, source, *, expected):
        require(
            expected == self.generation and self.current(), "stale retention reader"
        )
        reader = self._memory._reader
        base = reader.capture(owner, cut, prefix, source, expected=reader._generation)
        return _Session(self, base)


class _Session:
    def __init__(self, reader, base):
        self._reader = reader
        self._generation = reader.generation
        self._base = base
        self._pin = _pin([VERSION, self._generation, base.pin])

    @property
    def pin(self):
        return self._pin

    def advance(self, state, *, expected_pin):
        reader, gen = self._reader, self._generation
        if not reader.current() or reader.generation != gen:
            return RetainedRead("stale", gen)
        if type(expected_pin) is not str or expected_pin != self.pin:
            return RetainedRead("wrong_observation", gen)
        base = self._base.advance(state, expected_pin=self._base.pin)
        if base.status != "evaluated":
            return RetainedRead(base.status, gen, base)
        if not all(f.status == "inferred" for f in base.forecasts):
            return RetainedRead("base_refusal", gen, base)
        if not reader.correction_passed:
            return RetainedRead("correction_refusal", gen, base)
        key, raw = _pilot(reader._memory._reader, [base])
        pred, _, weights = reader._predict(key, raw)
        if not reader.current() or reader.generation != gen:
            return RetainedRead("stale", gen)
        mass = float(weights.sum())
        if np.array_equal(pred, raw):
            return RetainedRead("abstained", gen, base, mass)
        proposal = Forecast(
            "unqualified",
            gen,
            MODES[0],
            self.pin,
            tuple(tuple(map(float, row)) for row in pred[0, 0]),
        )
        return RetainedRead("diagnostic", gen, base, mass, proposal)
