"""Source-pinned HKB-07 motion memory, outside the factual and execution lanes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .contract import encode, name, require
from .mesh_dynamics import HISTORY, MAX_SAMPLES, MAX_STEPS, Path, compact_path, matrix, relative, train

POLICY = "hkb.mesh.v1"


def _hash(value):
    return sha256(encode(value)).hexdigest()


@dataclass(frozen=True)
class Witness:
    """Trusted measurement boundary. Source digests are receipts, not authentication."""
    owner: str
    context: str
    source: str
    group: str
    partition: str
    cut: int
    values: bytes
    shape: tuple

    @classmethod
    def measured(cls, owner, context, source, group, partition, cut, frames):
        a = matrix(frames, 2)
        return cls(owner, context, source, group, partition, cut,
                   np.ascontiguousarray(a, dtype="<f8").tobytes(), a.shape)

    def array(self):
        return np.frombuffer(self.values, dtype="<f8").reshape(self.shape)

    def receipt(self):
        return _hash([POLICY, self.owner, self.context, self.source, self.group,
                      self.partition, self.cut, self.shape, sha256(self.values).hexdigest()])


@dataclass(frozen=True)
class Channel:
    context: str
    evidence: str
    status: str
    path: Path | None
    validation: tuple

    def metadata(self):
        return (self.context, self.evidence, self.status, self.validation,
                None if self.path is None else self.path.digest)


@dataclass(frozen=True)
class Forecast:
    status: str
    generation: str
    context: str
    evidence: str | None = None
    frames: tuple = ()

    @property
    def execution_permitted(self):
        return False

    @property
    def factual_authority(self):
        return None


def direct(fit, prefix):
    """Flat ridge with the same two prefix frames predicting all future frames at once."""
    x = fit[:, :2].reshape(len(fit), -1)
    y = fit[:, 2:].reshape(len(fit), -1)
    a = x-x.mean(0)
    gram = a@a.T
    penalty = 1e-8 + .25*np.trace(gram)/len(gram)
    w = np.linalg.solve(gram + penalty*np.eye(len(gram)), y-y.mean(0))
    result = y.mean(0) + ((prefix.reshape(len(prefix), -1)-x.mean(0))@a.T)@w
    return result.reshape(len(prefix), fit.shape[1]-2, fit.shape[2])


def select(fit, cal, *, rms=False):
    """Path selection only on independent calibration. No access to test response."""
    target = cal[:, 2:]
    require(np.linalg.norm(target) > 1e-12, "silent calibration")
    trial = []
    for alpha in HISTORY:
        path = train(fit, alpha, rms=rms)
        trial.append((relative(path.predict(cal[:, :2]), target), alpha, path))
    score, _, path = min(trial, key=lambda row: row[:2])
    controls = (relative(cal[:, 1:2], target), relative(fit[:, 2:].mean(0), target),
                relative(direct(fit, cal[:, :2]), target))
    return path, (score, *controls)


def _compile(context, evidence, rows, rms, compact):
    train_rows, val_rows = ([r for r in rows if r.partition == p] for p in ("fit", "cal"))

    def denied(reason):
        return Channel(context, evidence, reason, None, ())

    if min(len(train_rows), len(val_rows)) < 4:
        return denied("insufficient_evidence")
    if min(len({r.group for r in part}) for part in (train_rows, val_rows)) < 2:
        return denied("insufficient_groups")
    if {r.values for r in train_rows}.intersection(r.values for r in val_rows):
        return denied("trajectory_overlap")
    if len({r.values for r in train_rows}) < 4:
        return denied("insufficient_distinct_motion")
    fit, cal = (np.stack([r.array() for r in part]) for part in (train_rows, val_rows))
    if np.linalg.norm(cal[:, 2:]) <= 1e-12:
        return denied("silent_calibration")
    path, scores = select(fit, cal, rms=rms)
    if compact:
        path, scores = compact_path(path, fit, cal, scores)
    ok = scores[0] < .95*min(scores[1:])
    return Channel(context, evidence, "qualified" if ok else "calibration_refusal", path, scores)


class MeshMemory:
    """Single-writer derived memory for one physical owner and time window.

    Acquiring or revoking a witness rebuilds only the affected context. Forecast
    objects never qualify as observations. No direct mutation of a Flat owner.
    """
    def __init__(self, owner, width, cut, horizon, *, rms=False, compact=False):
        require(type(width) is int and width in (128, 256, 512)
                and type(cut) is int and 2 <= cut <= 64
                and type(horizon) is int and 1 <= horizon <= MAX_STEPS, "physical window")
        require(type(rms) is type(compact) is bool, "gain and storage policy")
        self._layout = (name(owner), width, cut, horizon, rms, compact)
        self._rows = {}
        self._channels = {}
        self._epoch = 0
        self._generation = self._seal()

    def _seal(self):
        return _hash([POLICY, self._layout, self._epoch,
                      [ch.metadata() for _, ch in sorted(self._channels.items())]])

    @property
    def generation(self):
        return self._generation

    def channel(self, context):
        return self._channels.get(name(context))

    def receipts(self, context):
        return tuple(sorted(r.receipt() for r in self._rows.values() if r.context == context))

    def snapshot(self, owner, context, cut, *, expected):
        """Read immutable evidence for a derived reader in this generation."""
        require(self._seal() == self._generation == expected, "stale or corrupt memory")
        require(owner == self._layout[0] and type(cut) is int and cut == self._layout[2],
                "wrong physical window")
        ch = self.channel(context)
        require(ch is not None, "unknown context")
        rows = tuple(r for _, r in sorted(self._rows.items()) if r.context == context)
        require(_hash(sorted(r.receipt() for r in rows)) == ch.evidence, "changed evidence")
        return rows

    def revise(self, rows=(), *, revoke=(), expected):
        require(self._seal() == self._generation == expected, "stale or corrupt memory")
        require(type(rows) is tuple and type(revoke) is tuple and 0 < len(rows)+len(revoke) <= 1024,
                "bounded transaction")
        current = dict(self._rows)
        pins = {row.receipt(): k for k, row in current.items()}
        for pin in revoke:
            require(pin in pins, "unknown or repeated revocation")
            del current[pins.pop(pin)]
        owner, width, cut, horizon, rms, compact = self._layout
        seen = set()
        for r in rows:
            require(type(r) is Witness and r.owner == owner and type(r.cut) is int and r.cut == cut
                    and r.partition in ("fit", "cal") and type(r.values) is bytes
                    and type(r.shape) is tuple and r.shape == (horizon+2, width)
                    and len(r.values) == 8*(horizon+2)*width, "external Mesh observation")
            matrix(r.array(), 2)
            key = name(r.context), name(r.source)
            require(key not in seen and (key not in current or current[key] == r),
                    "conflicting witness, revoke its receipt first")
            seen.add(key)
            current[key] = r
        require(len(current) <= 1024, "journal budget")
        groups, sources, by_context = {}, {}, {}
        for _, r in sorted(current.items()):
            for index, value in ((groups, r.group), (sources, r.source)):
                require(index.setdefault(name(value), r.partition) == r.partition,
                        "partition overlap")
            by_context.setdefault(r.context, []).append(r)
        require(len(by_context) <= 16, "context budget")
        if current == self._rows:
            return self.generation
        fresh = {}
        for context, records in by_context.items():
            require(len(records) <= MAX_SAMPLES, "context sample budget")
            evidence = _hash(sorted(r.receipt() for r in records))
            old = self._channels.get(context)
            fresh[context] = (old if old and old.evidence == evidence else
                              _compile(context, evidence, records, rms, compact))
        require(self._generation == expected, "concurrent revision")
        self._rows, self._channels = current, fresh
        self._epoch += 1
        self._generation = self._seal()
        return self.generation

    def predict(self, owner, context, cut, prefix, *, expected):
        """Return a hypothesis only after qualification and pin checks."""
        def stop(reason):
            return Forecast(reason, self.generation, context)

        if expected != self.generation or self._seal() != expected:
            return stop("stale")
        if owner != self._layout[0] or type(cut) is not int or cut != self._layout[2]:
            return stop("wrong_scope")
        ch = self.channel(context)
        if ch is None:
            return stop("unknown_context")
        if ch.status != "qualified":
            return stop(ch.status)
        p = matrix(prefix, 2)
        require(p.shape == (2, self._layout[1]), "only two observed prefix frames")
        z = ch.path.predict(p[None])[0]
        if expected != self.generation:
            return stop("stale")
        return Forecast("inferred", expected, context, ch.evidence,
                        tuple(tuple(map(float, row)) for row in z))

    def allocation(self):
        return dict(signal_bytes=sum(len(r.values) for r in self._rows.values()),
                    paths_bytes=sum(len(c.path.packed()) for c in self._channels.values() if c.path),
                    metadata_bytes=len(encode([self._layout, self.generation, self._epoch,
                        [c.metadata() for c in self._channels.values()],
                        [(r.context, r.source, r.group, r.partition, r.receipt())
                         for r in self._rows.values()]])))
