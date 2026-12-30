"""Source-qualified localized M refresh, with Atlas as the only evidence owner.

This opt-in experiment does not change HKB or VASA runtime.  A snapshot contains
only compressed source receipt fingerprints plus structural dependency addresses, never fact values.
Between generations, a revision can change an event shared by different chart
keys (including a different predicate/context), so invalidate the *whole event*
in both old and new worlds.  Unaffected pages remain byte-identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil
import json
import zlib

from ..hkb.body import KnowledgeBody, _id, _receipt
from ..hkb.contract import encode, require
from ..hkb.joint import factual
from ..hkb.superposition import Memory, Slot, _build, _directory, _probe

MAX_SOURCES = 65536
MAX_INDEX_BYTES = 64 << 20


def _dependencies(body):
    require(type(body) is KnowledgeBody, "exact local HKB owner required")
    require(len(body._active) <= MAX_SOURCES, "dependency budget exceeded")
    rows = []
    for sid, (pin, row) in sorted(body._active.items()):
        # Both directions: facts can become divergent, disappear or reappear.
        pair = body.roles[row.predicate]
        keys = tuple(k + (pair[1] if k[4] == pair[0] else pair[0],)
                     for k in body._keys(row))
        rows.append((sid, sha256(encode(_receipt(pin))).hexdigest(),
                     _id(row.scope, row.event), keys))
    return tuple(rows)


def _pack(rows):
    raw = encode(rows)
    require(len(raw) <= MAX_INDEX_BYTES, "dependency byte budget exceeded")
    return zlib.compress(raw, 1)


def _unpack(data):
    require(type(data) is bytes and len(data) <= MAX_INDEX_BYTES,
            "bounded packed dependency index")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data, MAX_INDEX_BYTES + 1)
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
            and len(raw) <= MAX_INDEX_BYTES, "invalid dependency index")
    rows = json.loads(raw)
    require(type(rows) is list and len(rows) <= MAX_SOURCES,
            "invalid dependency count")
    return tuple((sid, pin, event, tuple(tuple(k) for k in keys))
                 for sid, pin, event, keys in rows)


def _index_digest(memory, packed):
    h = sha256(encode(["orange.local-m.v2", memory.owner._owner.namespace,
                      memory.epoch, memory.generation]))
    h.update(packed)
    return h.hexdigest()


@dataclass(frozen=True)
class Snapshot:
    memory: Memory
    dependencies: bytes
    digest: str

    @classmethod
    def capture(cls, memory):
        require(type(memory) is Memory and memory.current()
                and memory.content_current(), "current intact memory required")
        epoch = memory.epoch
        rows = _dependencies(memory.owner)
        require(memory.owner._atlas.epoch == epoch, "concurrent source update")
        packed = _pack(rows)
        return cls(memory, packed, _index_digest(memory, packed))

    def verify(self):
        return (type(self.memory) is Memory and self.memory.content_current()
                and self.digest == _index_digest(self.memory, self.dependencies))

    def index_bytes(self):
        return len(self.dependencies) + len(self.digest) + 8


@dataclass(frozen=True)
class Refresh:
    snapshot: Snapshot
    mode: str
    changed_sources: int
    dirty_addresses: int
    factual_reads: int
    reused_pages: int
    rebuilt_pages: int
    old_pages: int
    new_pages: int


def _dirty(old, new, predicates):
    a, b = ({r[0]: r for r in rows} for rows in (old, new))
    changed = {sid for sid in a.keys() | b.keys() if a.get(sid) != b.get(sid)}
    events = {m[sid][2] for sid in changed for m in (a, b) if sid in m}
    # Event IDs are scoped but not context-specific. Other Atlas variants
    # sharing an event can become conflicting even when their own pin is unchanged.
    keys = {key for m in (a, b) for r in m.values() if r[2] in events
            for key in r[3] if key[3] in predicates}
    return changed, keys


def _generation(memory, epoch, pages):
    h = sha256(_directory(memory.owner, memory.predicates, memory.width,
                          memory.seed, pages))
    for page in pages:
        h.update(page.signal)
    require(memory.owner._atlas.epoch == epoch, "concurrent source update")
    return Memory(memory.owner, memory.predicates, memory.width, memory.seed,
                  epoch, pages, h.hexdigest())


def refresh(prior: Snapshot, *, max_fragmentation=2):
    """Update affected pages from fresh Atlas facts; compact if fragmented.

    All returned objects are immutable generations; no body writes occur here.
    Current Memory and immutable Theta are independent. If the prior content
    or dependency manifest is damaged, refuse rather than bless stale bytes.
    A full rebuild discards all prior pages (including on compaction).
    """
    require(type(prior) is Snapshot and prior.verify(), "invalid prior snapshot")
    require(type(max_fragmentation) is int and 1 <= max_fragmentation <= 8,
            "fragmentation budget")
    m = prior.memory
    body = m.owner
    epoch = body._atlas.epoch
    require(epoch >= m.epoch, "source epoch went backwards")
    if epoch == m.epoch:
        return Refresh(prior, "noop", 0, 0, 0, len(m.pages), 0,
                       len(m.pages), len(m.pages))
    rows = _dependencies(body)
    changed, dirty = _dirty(_unpack(prior.dependencies), rows, m.predicates)
    new, mode, scans, reused, rebuilt = _local(m, epoch, dirty, max_fragmentation)
    packed = _pack(rows)
    snap = Snapshot(new, packed, _index_digest(new, packed))
    return Refresh(snap, mode, len(changed), len(dirty), scans,
                   reused, rebuilt, len(m.pages), len(new.pages))


def _local(m, epoch, dirty, max_fragmentation):
    """Internal engine; caller must derive dirty addresses from the actual owner."""
    require(type(max_fragmentation) is int and 1 <= max_fragmentation <= 8,
            "fragmentation budget")
    body = m.owner
    # Cached only for this transaction, never persisted as a second fact store.
    facts = {}
    def get(key):
        if key not in facts:
            f = factual(body, _probe(key))
            facts[key] = (Slot.from_facts(key, f), f.paired) if f.paired.rows else None
        return facts[key]

    present = {s.key for p in m.pages for s in p.slots}
    pages = []
    reused = rebuilt = 0
    for p in m.pages:
        if not any(s.key in dirty for s in p.slots):
            pages.append(p)
            reused += 1
            continue
        items = [get(s.key) for s in p.slots]
        items = [x for x in items if x is not None]
        if items:
            new_pages = _build(items, m.width, m.seed, {})
            pages.extend(new_pages)
            rebuilt += len(new_pages)
    entrants = []
    for key in sorted(dirty - present):
        item = get(key)
        if item is not None:
            entrants.append(item)
    if entrants:
        new_pages = _build(entrants, m.width, m.seed, {})
        pages.extend(new_pages)
        rebuilt += len(new_pages)
    # Keep untouched pages intact; sort by first key for deterministic read order.
    # A packed-layout reference can differ in bytes but must agree in recovered
    # fields. Avoid unbounded fragmentation after repeated insert/delete waves.
    pages.sort(key=lambda p: p.slots[0].key)
    slots = [s for p in pages for s in p.slots]
    require(len({s.key for s in slots}) == len(slots), "duplicate memory address")
    coordinates = sum(4 * s.mask.bit_count() for s in slots)
    floor = max(1, ceil(coordinates / (m.width * 3 / 4)))
    mode = "local"
    scans = len(facts)
    if len(pages) > max_fragmentation * floor + 1:
        require(body._atlas.epoch == epoch, "concurrent source update")
        new = Memory.acquire(body, m.predicates, width=m.width, seed=m.seed)
        mode = "compacted"
        scans += sum(k[3] in m.predicates for k in body._postings)
        reused = 0
        rebuilt = len(new.pages)
    else:
        new = _generation(m, epoch, tuple(pages))
    require(new.current() and new.content_current(), "unqualified generation")
    return new, mode, scans, reused, rebuilt
