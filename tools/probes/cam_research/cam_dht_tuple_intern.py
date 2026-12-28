"""One-shot exact native DHT tuple compaction for a detached disposable owner.

No native hook, persistent index, concurrency or checkpoint handling. The
caller explicitly guarantees exclusive quiescent ownership and no external
container aliases. The byte budget is a conservative staging estimate, not RSS.
"""
from __future__ import annotations

import math
import sys

from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.organism.trainer_handoff import data_sha256

MAX_REFS = 250_000
MAX_ELEMENTS = 4_000_000
MAX_STAGING_BYTES = 192 * 1024 * 1024
MAX_NODES = 2_000_000


def _limit(value, cap):
    if type(value) is not int or not 1 <= value <= cap:
        raise ValueError('Invalid explicit compaction budget')
    return value


def _owner_size(state, byte_budget):
    """Bound the entire data-only owner before any copied/digest tree.

    Count repeated objects per occurrence, including scalar/key payloads,
    unlike the measured unique tuple bytes. A four-fold safety factor covers
    new containers, transient exported logical trees and hash/key workspaces;
    it is deliberately conservative, not a allocator/RSS guarantee.
    """
    nodes = size = 0
    def visit(x, depth=0):
        nonlocal nodes, size
        kind = type(x)
        if depth > 16 or kind not in (dict, list, tuple, set, int, float, str, bool, bytes, type(None)):
            raise ValueError('Noncanonical native DHT owner data')
        if kind is float and not math.isfinite(x):
            raise ValueError('Nonfinite native DHT owner data')
        nodes += 1
        size += sys.getsizeof(x)
        if nodes > MAX_NODES or 4 * size > byte_budget:
            raise ValueError('Native DHT staging budget exceeded')
        if kind is dict:
            for k, v in x.items():
                visit(k, depth + 1); visit(v, depth + 1)
        elif kind in (list, tuple, set):
            for v in x:
                visit(v, depth + 1)
    visit(state)
    return 4 * size


def _check_owner(dht):
    if type(dht) is not SBCVSAShardedHippocampus:
        raise ValueError('Exact native DHT owner required')
    if (type(dht.n_blocks) is not int or not 8 <= dht.n_blocks <= 256
            or type(dht.block_len) is not int or not 1 <= dht.block_len <= 65536
            or type(dht.n_shards) is not int or not 1 <= dht.n_shards <= 4
            or type(dht.episodes_vsa) is not dict or not 1 <= len(dht.episodes_vsa) <= 9600
            or type(dht.shard_capacity) is not int or not len(dht.episodes_vsa) <= dht.shard_capacity
            or type(dht.episode_slot_codes) is not dict or type(dht.shard_buckets) is not list
            or len(dht.shard_buckets) != dht.n_shards):
        raise ValueError('Bounded canonical native DHT geometry required')
    dht._validate_next_episode_id()


def _codes(state, n_shards):
    slots, bank, shards = (state[k] for k in ('episode_slot_codes', 'episodes_vsa', 'shard_buckets'))
    for eid, codes in slots.items():
        if type(eid) is not int or type(codes) is not tuple or not codes:
            raise ValueError('Canonical native DHT slot receipt required')
        yield from codes
    for eid, entry in bank.items():
        if type(eid) is not int or type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not tuple or len(entry[0]) != n_shards:
            raise ValueError('Canonical native DHT episode receipt required')
        yield from entry[0]
    for shard in shards:
        if type(shard) is not dict:
            raise ValueError('Canonical native DHT shard required')
        for bucket, entries in shard.items():
            if type(bucket) is not int or type(entries) is not list:
                raise ValueError('Canonical native DHT bucket required')
            for entry in entries:
                if type(entry) is not tuple or len(entry) != 3 or type(entry[0]) is not int:
                    raise ValueError('Canonical native DHT bucket entry required')
                yield entry[1]


def _scan(state, dht, ref_budget, element_budget):
    refs = elements = 0
    for code in _codes(state, dht.n_shards):
        if (type(code) is not tuple or len(code) != dht.n_blocks
                or any(type(v) is not int or not 0 <= v < dht.block_len for v in code)):
            raise ValueError('Exact canonical native code required')
        refs += 1; elements += len(code)
        if refs > ref_budget or elements > element_budget:
            raise ValueError('Native DHT reference/element budget exceeded')
    return refs, elements


def _preflight(dht, refs, elements, staging_bytes):
    if type(dht) is not SBCVSAShardedHippocampus:
        raise ValueError('Exact native DHT owner required')
    refs = _limit(refs, MAX_REFS); elements = _limit(elements, MAX_ELEMENTS)
    staging_bytes = _limit(staging_bytes, MAX_STAGING_BYTES)
    state = vars(dht)
    # Reject foreign/cyclic/noncanonical object graphs before invoking any
    # native validation that might otherwise compare malformed values.
    estimate = _owner_size(state, staging_bytes)
    _check_owner(dht)
    nrefs, nelements = _scan(state, dht, refs, elements)
    return estimate, nrefs, nelements


def _digest(state):
    # Native data-only logical owner, includes counters, allocator, graph,
    # derived cache when present, role codes, and all other owner attributes.
    return data_sha256(export_runtime_tree(state))


def logical_owner_sha256(dht, *, max_refs=MAX_REFS, max_elements=MAX_ELEMENTS,
                         max_staging_bytes=MAX_STAGING_BYTES):
    _preflight(dht, max_refs, max_elements, max_staging_bytes)
    return _digest(vars(dht))


def _measure(state, dht):
    values = {}; owners = {}; refs = 0
    for code in _codes(state, dht.n_shards):
        values[code] = None; owners[id(code)] = code; refs += 1
    return dict(references=refs, unique_values=len(values), unique_tuple_owners=len(owners),
                tuple_shallow_bytes=sum(sys.getsizeof(x) for x in owners.values()))


def intern_native_dht_codes(dht, *, expected_sha256, disposable=False, quiescent=False,
                            max_refs=MAX_REFS, max_elements=MAX_ELEMENTS,
                            max_staging_bytes=MAX_STAGING_BYTES):
    """Compact identical immutable code tuples; no changes to logical state.

    `disposable` and `quiescent` are explicit caller attestations, not a lock.
    The bounded preflight performs no copied owner staging. All logical and
    identity-count validation is staged before the three container assignments.
    A failed final check restores the original container objects.
    """
    if disposable is not True or quiescent is not True:
        raise ValueError('Explicit disposable quiescent native DHT ownership required')
    if type(expected_sha256) is not str or len(expected_sha256) != 64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('Exact complete native DHT owner digest required')
    estimate, refs, elements = _preflight(dht, max_refs, max_elements, max_staging_bytes)
    state = vars(dht)
    if _digest(state) != expected_sha256:
        raise ValueError('Exact complete native DHT owner digest required')
    before = _measure(state, dht); cache = {}
    def intern(code):
        return cache.setdefault(code, code)
    replacements = {
        'episode_slot_codes': {i: tuple(intern(c) for c in slots) for i, slots in dht.episode_slot_codes.items()},
        'episodes_vsa': {i: (tuple(intern(c) for c in slots), sal) for i, (slots, sal) in dht.episodes_vsa.items()},
        'shard_buckets': [{k: [(i, intern(code), sal) for i, code, sal in entries]
                          for k, entries in shard.items()} for shard in dht.shard_buckets],
    }
    staged = dict(state); staged.update(replacements)
    _owner_size(staged, max_staging_bytes)
    after = _measure(staged, dht)
    if (_digest(staged) != expected_sha256 or _digest(state) != expected_sha256
            or after['references'] != before['references'] or after['unique_values'] != before['unique_values']
            or after['unique_tuple_owners'] != after['unique_values']):
        raise RuntimeError('Staged exact DHT tuple compaction invariant')
    original = {k: state[k] for k in replacements}
    try:
        state.update(replacements)
        if _digest(state) != expected_sha256 or _measure(state, dht) != after:
            raise RuntimeError('Committed exact DHT tuple compaction invariant')
    except BaseException:
        state.update(original)
        raise
    return dict(before=before, after=after, logical_sha256=expected_sha256,
                references=refs, elements=elements, estimated_staging_bytes=estimate,
                actual_rss_claimed=False, concurrent_safe=False)
