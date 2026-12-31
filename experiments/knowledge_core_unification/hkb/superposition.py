"""HKB-04. Address-bound superposition and joint unbinding of known subspaces.

The directory has addresses, known facet masks and receipt fingerprints. It
has no vertex, ordinal, predicted output, or endpoint name. The decoder sees
only this directory and the shared vector. Atlas remains a separate authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256, shake_256

import numpy as np

from .contract import Orientation, Query, encode, name, require
from .joint import factual
from .lattice import Field

LIMIT = 32.0
TOL = 1e-8


@lru_cache(maxsize=2)
def basis(width):
    """Fixed orthonormal synthesis frame. Columns 0..191 carry HMCE poles."""
    require(type(width) is int and width in (256, 512), "working width")
    # Use all rows also at 512, with no change to the typed axes.
    h = np.ones((1, 1))
    while len(h) < width:
        h = np.kron(h, [[1.0, 1.0], [1.0, -1.0]])
    indices = np.arange(256) * (width // 256)
    if width == 512:
        indices += np.arange(256) % 2
    data = np.ascontiguousarray(h[:, indices] / np.sqrt(width))
    return np.frombuffer(data.tobytes(), dtype=float).reshape(width, 256)


def address(q):
    require(len(q.orientations) == 1, "single grounded route required")
    o = q.orientations[0]
    return (q.scope, q.context, q.time, o.predicate, o.from_role, o.identity, o.to_role)


def _probe(key):
    scope, context, time, pred, role, who, to = key
    return Query(
        scope,
        context,
        time,
        "hkb-04-atlas",
        (0.0,) * 64,
        (),
        False,
        (Orientation(pred, role, who, to, 1.0),),
        (),
    )


@dataclass(frozen=True)
class Slot:
    key: tuple
    mask: int
    proof: str

    def indices(self):
        return [i for i in range(64) if self.mask >> i & 1]

    def columns(self, width, seed, *, key=None):
        msg = encode(["hkb.bind.v1", seed, self.key if key is None else key])
        bits = np.unpackbits(
            np.frombuffer(shake_256(msg).digest(width // 8), dtype=np.uint8)
        )
        signs = 1.0 - 2.0 * bits
        # A different orthogonal sign binding per directed address. Each
        # constituent is individually invertible before superposition.
        cols = [
            j for i in self.indices() for j in (3 * i, 3 * i + 1, 3 * i + 2, 192 + i)
        ]
        return signs[:, None] * basis(width)[:, cols]

    @classmethod
    def from_facts(cls, key, facts):
        return cls(
            key, facts.paired.mask, sha256(encode(facts.evidence.pins)).hexdigest()
        )


def values(field):
    return np.array([v for _, level, p in field.rows for v in (*p, level / 63.0)])


def _field(slot, recovered):
    rows = []
    for i, block in zip(slot.indices(), recovered.reshape(-1, 4), strict=True):
        p = block[:3]
        level = block[3] * 63.0
        if (
            not np.all(np.isfinite(block))
            or min(p) < -TOL
            or abs(p.sum() - 1) > TOL
            or abs(level - round(level)) > TOL
            or not 0 <= round(level) <= 63
        ):
            return None
        p = np.clip(p, 0.0, 1.0)
        p[p < 1e-13] = 0
        rows.append((i, round(level), tuple(map(float, p / p.sum()))))
    return Field(tuple(rows))


@dataclass(frozen=True)
class Page:
    slots: tuple
    signal: bytes

    @property
    def vector(self):
        return np.frombuffer(self.signal, dtype="<f8")

    def design(self, seed):
        return np.column_stack([s.columns(len(self.vector), seed) for s in self.slots])

    def unbind(self, seed):
        """Least squares removes other bindings before applying the learned law."""
        matrix = self.design(seed)
        x, _, rank, s = np.linalg.lstsq(matrix, self.vector, rcond=1e-12)
        if (
            rank != matrix.shape[1]
            or s[0] > LIMIT * s[-1]
            or np.max(np.abs(matrix @ x - self.vector)) > TOL
        ):
            return None
        rows = {}
        start = 0
        for slot in self.slots:
            end = start + 4 * slot.mask.bit_count()
            field = _field(slot, x[start:end])
            if field is None:
                return None
            rows[slot.key] = field
            start = end
        return rows


def _build(items, width, seed, previous):
    """Deterministic split for ill-conditioning. Keep a single dense field intact."""
    slots = tuple(s for s, _ in items)
    if slots in previous:
        return [previous[slots]]
    if sum(s.mask.bit_count() * 4 for s in slots) > width * 3 // 4 and len(slots) > 1:
        cut = len(slots) // 2
    else:
        v = sum(s.columns(width, seed) @ values(f) for s, f in items)
        page = Page(slots, v.astype("<f8").tobytes())
        result = page.unbind(seed)
        if result is not None and all(
            np.max(np.abs(values(result[s.key]) - values(f))) < TOL for s, f in items
        ):
            return [page]
        require(len(slots) > 1, "could not recover single field")
        cut = len(slots) // 2
    return _build(items[:cut], width, seed, previous) + _build(
        items[cut:], width, seed, previous
    )


@dataclass(frozen=True)
class Memory:
    """Immutable generation. refresh() never learns an operator or mutates a prior M."""

    owner: object
    predicates: tuple
    width: int
    seed: int
    epoch: int
    pages: tuple
    generation: str

    @classmethod
    def acquire(cls, body, predicates, *, width=256, seed=9413):
        basis(width)
        require(type(seed) is int and 0 <= seed < 2**32, "binding seed")
        require(
            type(predicates) is tuple
            and 0 < len(predicates) <= 32
            and all(name(p) in body.roles for p in predicates)
            and len(set(predicates)) == len(predicates),
            "memory predicates",
        )
        return cls(body, tuple(sorted(predicates)), width, seed, -1, (), "").refresh()

    def current(self):
        self.owner._atlas._check(self.owner._owner)
        return self.epoch == self.owner._atlas.epoch

    def content_current(self):
        """Check immutable page bytes against the recorded generation (not a signature)."""
        digest = sha256(_directory(self.owner, self.predicates, self.width, self.seed, self.pages))
        for page in self.pages:
            digest.update(page.signal)
        return digest.hexdigest() == self.generation

    def refresh(self):
        # A stale-but-intact generation may reuse its unchanged pages. An
        # altered page must never be blessed by hashing it into a new epoch.
        # The only unsigned state is the private empty acquire() bootstrap.
        require(
            (self.epoch == -1 and not self.pages and self.generation == "")
            or (self.epoch >= 0 and self.content_current()),
            "corrupt prior memory generation",
        )
        if self.current():
            return self
        body = self.owner
        epoch = body._atlas.epoch
        items = []
        for prefix in sorted(body._postings):
            pred, role = prefix[3:5]
            if pred not in self.predicates:
                continue
            left, right = body.roles[pred]
            key = prefix + (right if role == left else left,)
            facts = factual(body, _probe(key))
            if facts.paired.rows:
                items.append((Slot.from_facts(key, facts), facts.paired))
        old = {p.slots: p for p in self.pages}
        pages = tuple(_build(items, self.width, self.seed, old)) if items else ()
        digest = sha256(
            _directory(self.owner, self.predicates, self.width, self.seed, pages)
        )
        for page in pages:
            digest.update(page.signal)
        require(body._atlas.epoch == epoch, "concurrent modification")
        return Memory(
            body,
            self.predicates,
            self.width,
            self.seed,
            epoch,
            pages,
            digest.hexdigest(),
        )

    def recover(self, key):
        """No Atlas payload or unbound feature cache crosses this boundary."""
        if not self.current():
            return "stale", None
        if not self.content_current():
            return "interference", None
        for page in self.pages:
            for slot in page.slots:
                if slot.key == key:
                    result = page.unbind(self.seed)
                    return (
                        ("recovered", result[key])
                        if result is not None
                        else ("interference", None)
                    )
        return "missing", None

    def allocation(self):
        return {
            "pages": len(self.pages),
            "slots": sum(len(p.slots) for p in self.pages),
            "payload": sum(len(p.signal) for p in self.pages),
            "directory": len(
                _directory(
                    self.owner, self.predicates, self.width, self.seed, self.pages
                )
            ),
            "generation_and_epoch": len(self.generation) + 8,
        }


def _directory(body, predicates, width, seed, pages):
    return encode(
        [
            "hkb.memory.v1",
            body._owner.namespace,
            predicates,
            width,
            seed,
            [[(s.key, hex(s.mask), s.proof) for s in p.slots] for p in pages],
        ]
    )
