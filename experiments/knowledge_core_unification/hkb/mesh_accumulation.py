"""HKB-10. Source-revisable effect memory with a frozen HKB-09 sensor.

Only trusted pairs of physical witnesses may update M. Interpolation returns
a diagnostic hypothesis, never authority to run an intervention or learn from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .contract import decode, encode, integer, keys, name, require
from .mesh_attention import MODES, MetabolicState, _frozen, _pin
from .mesh_dynamics import matrix
from .mesh_error import ErrorAttention, ErrorRead, _pilot
from .mesh_memory import Forecast, Witness

VERSION = "hkb.mesh.accumulation.v1"
MAX_PAIRS = 64


def _distance(left, right):
    return np.linalg.norm(left[:, None] - right[None, :], axis=2)


def _simplex(rows):
    """Project each row onto nonnegative weights of unit mass in Euclidean norm."""
    ordered = np.sort(rows, axis=1)[:, ::-1]
    shift = (np.cumsum(ordered, axis=1) - 1) / np.arange(1, rows.shape[1] + 1)
    last = np.count_nonzero(ordered > shift, axis=1) - 1
    return np.maximum(rows - shift[np.arange(len(rows)), last, None], 0.0)


def _operator(pilots):
    """Ordinary kriging with linear variogram. Reject ambiguous pilot geometry."""
    n = len(pilots)
    if n == 0:
        return 1.0, _frozen(np.empty((1, 0)))
    d = _distance(pilots, pilots)
    scale = float(np.max(d)) or 1.0
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = d / scale
    system[-1, -1] = 0.0
    require(np.linalg.cond(system) < 1e10, "indistinguishable pilots")
    # Keep only the mapping to weights. The last solution is a multiplier.
    operator = np.linalg.solve(system, np.eye(n + 1)[:, :n])
    require(
        np.max(np.abs(system[:n] @ operator - np.eye(n))) < 1e-8,
        "unstable interpolation",
    )
    return scale, _frozen(operator)


@dataclass(frozen=True)
class _Source:
    source: str
    group: str
    prefix: str
    evidence: tuple[str, str]

    def receipt(self):
        return _pin([VERSION, self.source, self.group, self.prefix, self.evidence])


def _prefix_id(z):
    return sha256(np.where(z == 0, 0.0, z).astype("<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class _State:
    epoch: int
    sources: tuple[_Source, ...]
    keys: np.ndarray
    errors: np.ndarray
    scale: float
    operator: np.ndarray

    @classmethod
    def compile(cls, epoch, entries):
        rows = [entries[k] for k in sorted(entries)]
        sources = tuple(r[0] for r in rows)
        require(len({s.prefix for s in sources}) == len(rows), "repeated prefix")
        pilots = _frozen(np.asarray([r[1] for r in rows]).reshape(-1, 64))
        errors = _frozen(np.asarray([r[2] for r in rows]).reshape(-1, 5, 256))
        scale, operator = _operator(pilots)
        return cls(epoch, sources, pilots, errors, scale, operator)

    def metadata(self, scope):
        return (
            encode(
                [
                    VERSION,
                    scope,
                    self.epoch,
                    self.scale,
                    [vars(s) for s in self.sources],
                    [
                        (a.shape, a.dtype.str)
                        for a in (self.keys, self.errors, self.operator)
                    ],
                ]
            )
            + b"\n"
        )

    def seal(self, scope):
        h = sha256(self.metadata(scope))
        for a in (self.keys, self.errors, self.operator):
            h.update(a.tobytes())
        return h.hexdigest()

    def weights(self, query):
        require(bool(self.sources), "empty memory")
        rhs = np.column_stack(
            (_distance(query, self.keys) / self.scale, np.ones(len(query)))
        )
        return _simplex(rhs @ self.operator)

    def apply(self, query, baseline):
        """Pre-admission operation. Only the continuation branch may change."""
        out = baseline.copy()
        if self.sources:
            out[:, 0] += np.tensordot(self.weights(query), self.errors, axes=1)
        return out


@dataclass(frozen=True)
class AccumulationRead:
    status: str
    generation: str
    base: ErrorRead | None = None
    proposal: Forecast | None = None


class AccumulatingMemory:
    """Single-writer residual memory pinned to one owner and compiled reader.

    A row is a pair of separately obtained sustain/withdraw observations.
    Receipts protect consistency, not authenticity. The caller must trust the
    measurement boundary. Source names are never supplied to the interpolator.
    """

    def __init__(self, reader):
        require(type(reader) is ErrorAttention and reader.current(), "current reader")
        self._reader = reader
        self._scope = reader._evidence
        self._state = _State.compile(0, {})
        self._generation = self._state.seal(self._scope)

    @property
    def generation(self):
        return self._generation

    def current(self):
        try:
            return (
                self._reader.current()
                and self._reader._evidence == self._scope
                and self._state.seal(self._scope) == self.generation
            )
        except (ValueError, AttributeError, TypeError):
            return False

    def receipts(self):
        require(self.current(), "stale memory")
        return {s.source: s.receipt() for s in self._state.sources}

    def allocation(self):
        require(self.current(), "stale memory")
        state = self._state
        return {
            "pairs": len(state.sources),
            "keys": state.keys.nbytes,
            "effects": state.errors.nbytes,
            "operator": state.operator.nbytes,
            "metadata": len(state.metadata(self._scope)) + len(self.generation),
        }

    def checkpoint(self):
        """Canonical derived state only. Persist the trusted generation separately."""
        require(self.current(), "stale memory")
        state = self._state
        return b"".join(
            (
                state.metadata(self._scope),
                state.keys.tobytes(),
                state.errors.tobytes(),
                state.operator.tobytes(),
            )
        )

    @classmethod
    def restore(cls, reader, packet, *, expected):
        """Reopen under an independently trusted, current generation.

        No pickle or arbitrary tensor shapes. Recompute the operator from the
        keys and compare the complete seal before exposing any state.
        """
        require(
            type(packet) is bytes
            and 0 < len(packet) <= 2 << 20
            and type(expected) is str
            and sha256(packet).hexdigest() == expected,
            "checkpoint mismatch",
        )
        memory = cls(reader)
        header, delimiter, raw = packet.partition(b"\n")
        meta = decode(header, limit=1 << 19)
        require(
            delimiter
            and type(meta) is list
            and len(meta) == 6
            and meta[0] == VERSION
            and meta[1] == memory._scope
            and type(meta[4]) is list,
            "checkpoint scope",
        )
        n = len(meta[4])
        require(
            n <= MAX_PAIRS and len(raw) == 8 * n * (64 + 5 * 256 + n + 1),
            "checkpoint size",
        )
        data = np.frombuffer(raw, dtype="<f8")
        require(np.isfinite(data).all(), "checkpoint values")
        pilots = data[: n * 64].reshape(n, 64)
        residuals = data[n * 64 : n * (64 + 5 * 256)].reshape(n, 5, 256)
        entries = {}
        for i, row in enumerate(meta[4]):
            keys(row, "source group prefix evidence")
            evidence = row["evidence"]
            require(
                type(evidence) is list
                and len(evidence) == 2
                and all(
                    type(v) is str
                    and len(v) == 64
                    and all(x in "0123456789abcdef" for x in v)
                    for v in (row["prefix"], *evidence)
                ),
                "checkpoint receipts",
            )
            source = _Source(
                name(row["source"]), name(row["group"]), row["prefix"], tuple(evidence)
            )
            entries[source.source] = source, pilots[i], residuals[i]
        state = _State.compile(integer(meta[2]), entries)
        require(
            state.seal(memory._scope) == expected and reader.current(),
            "checkpoint drift",
        )
        memory._state, memory._generation = state, expected
        return memory

    def _measure(self, a, b, *, partition="support"):
        reader = self._reader
        for w, mode in zip((a, b), MODES, strict=True):
            require(
                type(w) is Witness
                and w.owner == reader._owner
                and type(w.cut) is int
                and w.cut == reader._cut
                and w.partition == partition
                and w.context == mode
                and type(w.shape) is tuple
                and w.shape == (7, 256)
                and type(w.values) is bytes
                and len(w.values) == 7 * 256 * 8,
                f"physical {partition} only",
            )
            matrix(w.array(), 2)
        prefix = a.array()[:2]
        require(
            name(a.source) == name(b.source)
            and name(a.group) == name(b.group)
            and np.array_equal(prefix, b.array()[:2]),
            "unpaired support",
        )
        source = _Source(
            a.source, a.group, _prefix_id(prefix), (a.receipt(), b.receipt())
        )
        if reader._profile is not None and partition != "verify":
            require(not reader._profile.overlaps(source), "verification overlap")
        return source, prefix, a.array()[2:] - b.array()[2:]

    def revise(self, rows=(), *, expected, revoke=()):
        """Atomic insertion, removal or replacement. Identical writes are inert."""
        fresh, _ = self._prepare(rows, expected=expected, revoke=revoke)
        if fresh is not self._state:
            self._state, self._generation = fresh, fresh.seal(self._scope)
        return self.generation

    def _prepare(self, rows, *, expected, revoke, collect=False):
        """Stage a revision and expose only newly opened routes to its compiler."""
        require(expected == self.generation and self.current(), "stale memory")
        require(
            type(rows) is tuple
            and type(revoke) is tuple
            and len(rows) % 2 == 0
            and 0 < len(rows) + len(revoke) <= 3 * MAX_PAIRS,
            "bounded paired transaction",
        )
        state, reader = self._state, self._reader
        entries = {
            s.source: (s, state.keys[i], state.errors[i])
            for i, s in enumerate(state.sources)
        }
        receipts = {s.receipt(): s.source for s in state.sources}
        for pin in revoke:
            require(
                type(pin) is str and pin in receipts, "unknown or repeated revocation"
            )
            del entries[receipts.pop(pin)]
        known = reader._memory.snapshot(
            reader._owner, MODES[0], reader._cut, expected=reader._generation
        )
        fixed_sources = {w.source for w in known}
        fixed_groups = {w.group for w in known}
        fixed_prefixes = {_prefix_id(w.array()[:2]) for w in known}
        seen, opened = set(), {}
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            s, z, actual = self._measure(a, b)
            require(
                s.source not in fixed_sources
                and s.group not in fixed_groups
                and s.prefix not in fixed_prefixes,
                "fit or calibration overlap",
            )
            require(s.source not in seen, "duplicate update")
            seen.add(s.source)
            if s.source in entries:
                require(entries[s.source][0] == s, "conflict: revoke prior pair")
                continue
            require(len(entries) < MAX_PAIRS, "support capacity")
            session = reader.capture(
                reader._owner, reader._cut, z, s.source, expected=reader._generation
            )
            result = session.advance(MetabolicState(1.0, 0.0), expected_pin=session.pin)
            require(result.status == "evaluated", "incomplete support")
            pilots, pair = _pilot(reader, [result])
            residual = actual - (pair[0, 0] - pair[0, 1])
            require(np.isfinite(residual).all(), "nonfinite residual")
            entries[s.source] = (s, pilots[0], residual)
            if collect:
                opened[s.source] = (pilots, pair)
        if tuple(entries[k][0] for k in sorted(entries)) == state.sources:
            return state, {}
        fresh = _State.compile(state.epoch + 1, entries)
        require(expected == self.generation and self.current(), "concurrent revision")
        return fresh, opened

    def capture(self, owner, cut, prefix, source, *, expected):
        require(expected == self.generation and self.current(), "stale memory")
        session = self._reader.capture(
            owner, cut, prefix, source, expected=self._reader._generation
        )
        return _Session(self, session, expected)


class _Session:
    """A pending or completed read cannot cross a memory revision."""

    def __init__(self, memory, base, generation):
        self._memory = memory
        self._base = base
        self._generation = generation
        self._pin = _pin([VERSION, generation, base.pin])

    @property
    def pin(self):
        return self._pin

    def advance(self, state, *, expected_pin):
        m, gen = self._memory, self._generation
        if not m.current() or gen != m.generation:
            return AccumulationRead("stale", gen)
        if type(expected_pin) is not str or expected_pin != self.pin:
            return AccumulationRead("wrong_observation", gen)
        base = self._base.advance(state, expected_pin=self._base.pin)
        if base.status != "evaluated":
            return AccumulationRead(base.status, gen, base)
        if not m._state.sources:
            return AccumulationRead("unchanged", gen, base)
        if not all(f.status == "inferred" for f in base.forecasts):
            return AccumulationRead("base_refusal", gen, base)
        pilots, original = _pilot(m._reader, [base])
        updated = m._state.apply(pilots, original)[0, 0]
        if not m.current() or gen != m.generation:
            return AccumulationRead("stale", gen)
        # Existing calibration is for the base reader. Never inherit its admission.
        proposal = Forecast(
            "unqualified",
            gen,
            MODES[0],
            self.pin,
            tuple(tuple(map(float, row)) for row in updated),
        )
        return AccumulationRead("diagnostic", gen, base, proposal)
