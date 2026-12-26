"""Temporary synaptic residency for a single-owner cortical wake worker.

The CPU owns the neurons and chemistry. Only FB/REC projections, clocks and
local updates run on the chosen device. Exit is a storage barrier, not a
transaction: even on an exception the host gets the latest partial state.
A failed wave must be discarded by its owner. Sleep, external observation,
checkpoints and speculative branching belong outside this scope.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import weakref

import torch

from ..core import synapse as native
from ..core.local_credit_hooks import ACTIVE

_BUSY = weakref.WeakSet()
_LOCK = threading.Lock()
_HOST = ContextVar("cortical_host_matvec", default=None)
_ORDERED = ContextVar("cortical_ordered_matvec", default=None)


def projection_for(syn):
    """Return a scoped gated reduction only for the owning synapse."""
    scope = _ORDERED.get()
    if scope is None or syn not in scope[0]:
        return host_projection(syn)
    from .ordered_projection import ordered_cuda

    def apply(x, w):
        if w.size(0)!=syn.n_post or w.size(1)>syn.n_pre:
            raise ValueError("Unqualified post-gate layout, use the host dot product")
        y = ordered_cuda(x,w)
        scope[1]["ordered_matvecs"] += 1
        scope[1]["ordered_block_bytes"] += x.nbytes+w.nbytes
        return y
    return apply


def host_projection(syn):
    """Optional CPU reduction of a gated block for paired FP32 diagnostics."""
    scope = _HOST.get()
    if scope is None or syn not in scope[0]:
        return None

    def apply(x, w):
        scope[1]["host_block_bytes"] += x.nbytes+w.nbytes
        scope[1]["host_matvecs"] += 1
        return (x.cpu() @ w.cpu().t()).to(x.device)
    return apply


def _release_buffers(syn):
    for cache in (native._MASK_FLOAT_CACHE, native._HET_DECAY_CACHE,
                  native._W_EFF_CACHE, native._BRANCH_SPANS):
        cache.pop(syn, None)


@contextmanager
def resident_synapses(columns, device, *, paths=("w_rec","w_fb"), host_matvec=False,
                      host_paths=None, ordered=False):
    """Stage once per wake wave. host_paths selects just the CPU reductions.

    The legacy host_matvec switch selects all staged paths. A CPU device
    provides the same ownership boundary for tests without a GPU.
    """
    device = torch.device(device)
    paths = tuple(paths)
    if (device.type not in ("cpu","cuda") or not paths or len(set(paths)) != len(paths)
            or not set(paths) <= {"w_rec","w_fb"}):
        raise ValueError("Unsupported or duplicate resident projection")
    if host_paths is not None:
        host_paths = tuple(host_paths)
        if (host_matvec or not host_paths or len(set(host_paths)) != len(host_paths)
                or not set(host_paths) <= set(paths)):
            raise ValueError("Select distinct staged host paths or host_matvec, not both")
    else:
        host_paths = paths if host_matvec else ()
    columns = tuple(columns)
    owners = [getattr(c, name) for c in columns for name in paths]
    host = frozenset(getattr(c, name) for c in columns for name in host_paths)
    if not owners or len(set(owners)) != len(owners):
        raise ValueError("Need distinct, nonempty synapse owners")
    if host and (any(not s.enable_block_sparse for s in host) or _HOST.get() is not None):
        raise ValueError("Host matvec requires a non-nested block-sparse wave")
    if ordered and (device.type!="cuda" or host or _ORDERED.get() is not None
                    or any(not s.enable_block_sparse for s in owners)):
        raise ValueError("Ordered reduction requires a dedicated CUDA block-sparse wave")
    if torch.is_inference_mode_enabled() or ACTIVE.get() is not None:
        raise ValueError("Move storage outside inference mode and credit observation")
    if ordered:
        from .ordered_projection import qualify
        for rows,width in sorted({(s.n_post,s.n_pre) for s in owners}):
            qualify(device,rows,width)
    with _LOCK:
        if any(s in _BUSY for s in owners):
            raise ValueError("Synapse already resident")
        _BUSY.update(owners)
    original, copies, versions, storage_owners = [], {}, {}, {}
    storage_ranges = {}
    try:
        # Keep shared lateral kernels shared. Do not expose a half-moved
        # column on allocation failure, even in a multi-column wave.
        with torch.no_grad():
            for syn in owners:
                if syn.enable_het_syn:
                    syn._ensure_het_syn_state()
                for key, t in vars(syn).items():
                    if not torch.is_tensor(t):
                        continue
                    if t.device.type != "cpu" or t.requires_grad or t.is_inference():
                        raise ValueError("Expected ordinary, local CPU tensors")
                    # Preserve identical objects. Do not split distinct views
                    # of one storage into independently writable allocations.
                    if t.numel():
                        backing = t.untyped_storage()
                        storage = backing.data_ptr()
                        if storage_owners.setdefault(storage,id(t)) != id(t):
                            raise ValueError("Distinct synaptic views share a storage")
                        storage_ranges[storage] = storage + backing.nbytes()
                    if id(t) not in copies:
                        copies[id(t)] = t.to(device=device, copy=True)
                        versions[id(t)] = copies[id(t)]._version
                    original.append((syn,key,t))
            # Separately wrapped external CPU buffers may have distinct
            # Storage identities/base pointers but still overlap physical
            # bytes. Independent residency would split their aliasing and
            # make the write-back order change state. Fail before publishing.
            ranges = sorted(storage_ranges.items())
            if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
                raise ValueError("Distinct synaptic storage ranges overlap")
            stats = dict(device=str(device),synapses=len(owners),
                         staged_bytes=sum(v.nbytes for v in copies.values()),written_bytes=0,
                         host_matvecs=0,host_block_bytes=0,host_paths=list(host_paths),
                         ordered_matvecs=0,ordered_block_bytes=0)
            for syn,key,t in original:
                setattr(syn,key,copies[id(t)])
        scope = _HOST.set((host,stats)) if host else None
        local_scope = _ORDERED.set((frozenset(owners),stats)) if ordered else None
        try:
            yield stats
        finally:
            if local_scope is not None:
                _ORDERED.reset(local_scope)
            if scope is not None:
                _HOST.reset(scope)
            with torch.no_grad():
                try:
                    written, current = set(), {}
                    for syn,key,t in original:
                        local = getattr(syn,key)
                        if current.setdefault(id(t),local) is not local:
                            raise ValueError("An aliased synaptic tensor was rebound inside a wave")
                        if (not torch.is_tensor(local) or local.shape != t.shape or
                                local.dtype != t.dtype or local.device != copies[id(t)].device):
                            raise ValueError("A wake wave changed the synaptic buffer layout")
                    for syn,key,t in original:
                        local = current[id(t)]
                        if (local is not copies[id(t)] or local._version != versions[id(t)]) and id(t) not in written:
                            t.copy_(local)
                            written.add(id(t))
                            stats["written_bytes"] += t.nbytes
                finally:
                    for syn,key,t in original:
                        setattr(syn,key,t)
                    for syn in owners:
                        _release_buffers(syn)
    finally:
        with _LOCK:
            _BUSY.difference_update(owners)
