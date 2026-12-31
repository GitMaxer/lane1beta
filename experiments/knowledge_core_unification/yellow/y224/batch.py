"""Y224: bounded exact batch read of the current HKB distributed memory.

No persistent read cache, learned parameters, Atlas feature values or native
hooks. Each requested page is decoded once, using the original Page.unbind.
The entire immutable generation is checked before any field is returned.
"""
from dataclasses import dataclass
from experiments.knowledge_core_unification.hkb.superposition import Memory

MAX_BATCH = 4096


@dataclass(frozen=True)
class Batch:
    rows: tuple
    generation: str
    requested: int
    decoded_pages: int
    integrity_checks: int


def recover_many(memory, keys):
    """Preserve order, duplicates, stock status and exact reconstructed fields.

    This is read-only and candidate-facing, not a factual authorization. A
    source epoch change at any point invalidates the entire batch. The caller
    must still use the current typed factual lane before acting on any field.
    No unbound value survives except in the caller's requested response.
    """
    if type(memory) is not Memory or type(keys) is not tuple or len(keys) > MAX_BATCH:
        raise ValueError('bounded tuple of HKB addresses required')
    if any(type(k) is not tuple or len(k) != 7 for k in keys):
        raise ValueError('address shape')
    # The wire contract uses opaque string fields and an exact integer time.
    if any(type(k[2]) is not int or any(type(k[i]) is not str for i in (0,1,3,4,5,6)) for k in keys):
        raise ValueError('address type')
    pin = memory.generation
    n = len(keys)
    def refused(status, checks=0, pages=0):
        return Batch(((status, None),) * n, pin, n, pages, checks)
    if not n:
        return Batch((), pin, 0, 0, 0)
    if not memory.current():
        return refused('stale')
    if not memory.content_current():
        return refused('interference', 1)
    pending = set(keys)
    found = {}
    decoded_pages = 0
    for p in memory.pages:
        wanted = tuple(s.key for s in p.slots if s.key in pending)
        if not wanted:
            continue
        # Same numerical solver, rank/condition/residual/simplex tests as stock.
        fields = p.unbind(memory.seed)
        decoded_pages += 1
        for k in wanted:
            found[k] = ('recovered', fields[k]) if fields is not None else ('interference', None)
            pending.discard(k)
        if not pending:
            break
    if not memory.current():
        return refused('stale', 1, decoded_pages)
    return Batch(tuple(found.get(k, ('missing', None)) for k in keys), pin, n, decoded_pages, 1)
