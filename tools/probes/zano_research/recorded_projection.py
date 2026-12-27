"""Wave43 ingredient: raw zonal-row reuse on a recorded native Mesh stream.

Detached CPU B=1 replay; no live acceleration, callbacks, C kernel, guessed
chemistry or topology change. Candidate executes native integrate's exact
code with a private globals dictionary, replacing only the raw projection
helper. Every native admission, gain, recurrence, telemetry and trace update
still runs on every recorded tick. The independent oracle uses the actual
native method. Source pin follows the existing Wave42 qualification.
"""
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, fields
import inspect
import struct
from time import perf_counter_ns
from types import FunctionType

import torch

from ziwago.cortex import moe_cortex as _native
from .native_factorized_dynamics import _source_guard, NATIVE_SOURCE_SHA256

Mesh = _native.CorticalSynapticMesh
_PROJECT = _native._project_zonal_events
_UNWRAPPED = inspect.unwrap(Mesh.integrate)
_MAX_TICKS = 256
_MAX_GEOMETRY = (16, 1024, 8)
_MAX_RETAINED_TENSOR_BYTES = 64*1024*1024


def _same(x, y):
    """Logical tensor bytes (including signed zero) and exact owner values."""
    if type(x) is not type(y):
        return False
    if torch.is_tensor(x):
        return (x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
                and torch.equal(x.detach().contiguous().view(torch.uint8),
                                y.detach().contiguous().view(torch.uint8)))
    if isinstance(x, float):
        return struct.pack("!d", x) == struct.pack("!d", y)
    if type(x) is dict:
        return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
    if type(x) in (list, tuple):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if type(x) in (_native.MeshChemicalSnapshot, _native.MeshPopulationPattern):
        return all(_same(getattr(x, f.name), getattr(y, f.name)) for f in fields(x))
    return x == y


def _bare(owner,read_only_methods=()):
    """Copy private mesh state, not the recorder method injected on its instance."""
    out=copy(owner)
    out.__dict__=dict(vars(owner))
    out.__dict__.pop("integrate",None)
    for key in read_only_methods:out.__dict__.pop(key,None)
    return deepcopy(out)


def _tensor_payload(value):
    """Count unique retained CPU tensor storage only; not process RSS."""
    seen={}
    for t in _native._iter_runtime_tensors(value):
        storage=t.untyped_storage()
        seen[storage.data_ptr()]=storage.nbytes()
    return sum(seen.values())


def _native_equal(a,b):
    if not _same(vars(a),vars(b)):
        raise AssertionError("recorded native owner mismatch")


def _validate_owner(owner):
    from .held_mesh_replay import _OWNER_FIELDS, _execution_context_supported
    if (type(owner) is not Mesh or set(vars(owner)) != _OWNER_FIELDS
            or not _execution_context_supported() or torch.get_default_dtype()!=torch.float32):
        raise ValueError("recorded replay requires a canonical native owner")
    z,n,k=owner.n_zones,owner.n_population,owner.connections_per_source
    if not all(type(v) is int and 0<v<=hi for v,hi in zip((z,n,k),_MAX_GEOMETRY)):
        raise ValueError("recorded replay geometry limit")
    shapes={"population_state":(1,n),"eligibility":(z,n,k),"recurrent_eligibility":(n,k),
            "zone_connection_weights":(z,n,k),"recurrent_connection_weights":(n,k),
            "zone_targets":(z,n,k),"recurrent_targets":(n,k)}
    storage=set()
    for name,shape in shapes.items():
        t=getattr(owner,name)
        dtype=torch.long if name.endswith("targets") else torch.float32
        if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=dtype
                or tuple(t.shape)!=shape or t.layout!=torch.strided or not t.is_contiguous()
                or t.requires_grad or t.is_neg() or t.is_conj() or t.storage_offset()!=0
                or t.untyped_storage().nbytes()!=t.numel()*t.element_size()):
            raise ValueError("recorded replay requires canonical CPU tensor storage")
        if t.untyped_storage().data_ptr() in storage:
            raise ValueError("recorded replay owner alias")
        storage.add(t.untyped_storage().data_ptr())
        if dtype == torch.long and not bool(((t>=0)&(t<n)).all()):
            raise ValueError("recorded graph target")
        if dtype == torch.float32 and not bool(torch.isfinite(t).all()):
            raise ValueError("recorded owner nonfinite")


class _ZoneProjection:
    """Raw densest native projection only; all chemical gains run natively.

    One fixed graph per recorded segment. Every changed zone is projected
    with the original helper in original contact order. Exact raw +0/-0
    comparisons; no incremental sum/subtract or skipped physical tick.
    """
    def __init__(self, owner):
        self.graph=(owner.zone_targets,owner.zone_connection_weights)
        self.versions=tuple(t._version for t in self.graph)
        self.previous=None
        self.projected=None
        self.rows=0
        self.full_rows=0
        self.dirty_by_tick=[]

    def __call__(self,spikes,targets,weights,k,*,allow_sparse=False):
        if (targets is not self.graph[0] or weights is not self.graph[1]
                or tuple(t._version for t in self.graph)!=self.versions):
            raise RuntimeError("recorded projection graph changed")
        if (type(spikes) is not torch.Tensor or spikes.dtype!=torch.float32
                or spikes.device.type!="cpu" or spikes.ndim!=3 or spikes.shape[1]!=1
                or not spikes.is_contiguous() or spikes.is_neg() or spikes.is_conj()
                or spikes.requires_grad):
            raise ValueError("recorded projection requires canonical B1 FP32 spikes")
        z=spikes.shape[0]
        if self.previous is None:
            dirty=torch.arange(z)
        else:
            dirty=(spikes.view(torch.int32)!=self.previous.view(torch.int32)).flatten(1).any(1).nonzero(as_tuple=True)[0]
        count=dirty.numel()
        self.rows+=count
        self.full_rows+=z
        self.dirty_by_tick.append(count)
        if count==z:
            self.projected=_PROJECT(spikes,targets,weights,k,allow_sparse=False)
            self.previous=spikes.clone()
        elif count:
            fresh=_PROJECT(spikes.index_select(0,dirty),targets.index_select(0,dirty),
                           weights.index_select(0,dirty),k,allow_sparse=False)
            self.projected.index_copy_(0,dirty,fresh)
            self.previous.index_copy_(0,dirty,spikes.index_select(0,dirty))
        # B=1 is always dense in the qualified native helper, regardless
        # of its sparse_projection flag. Native integrate never mutates
        # this raw projected field: qualification creates a new tensor.
        return self.projected


def _cache_integrator(cache):
    # No global monkeypatch for the optimized computation. Source pin and
    # callable identity ensure this code was reviewed; all other globals
    # and the full native validation/physics code are identical to native.
    if _UNWRAPPED.__closure__ is not None:
        raise RuntimeError("unsupported native integrate closure")
    g=dict(_UNWRAPPED.__globals__)
    g["_project_zonal_events"]=cache
    fn=FunctionType(_UNWRAPPED.__code__,g,_UNWRAPPED.__name__,
                    _UNWRAPPED.__defaults__,None)
    fn.__kwdefaults__=_UNWRAPPED.__kwdefaults__
    return fn


@dataclass
class _Call:
    kwargs: dict
    frame: object
    after: object


@dataclass
class _Segment:
    start: object
    calls: list


class Recorder:
    """Bounded, scoped observer of the actual exact native call stream.

    Apply only to an isolated disposable owner while no other task/thread
    can access it. All calls still execute the untouched native method.
    Distinct pre-state or native clock reset starts a new segment; never
    pretend generation rollback or learning is a contiguous physical tick.
    """
    def __init__(self, owner, max_ticks=128, *, read_only_core=None):
        _source_guard()
        self.owner=owner
        self.read_only_core=read_only_core
        self.read_only_methods=self._evaluation_methods()
        _validate_owner(_bare(owner,self.read_only_methods))
        if type(max_ticks) is not int or not 1<=max_ticks<=_MAX_TICKS:
            raise ValueError("recorded tick cap")
        self.limit=max_ticks
        self.segments=[]
        self.ticks=0
        self.closed=False
        self.capture_completed=False
        self.retained_tensor_bytes=0

    def _evaluation_methods(self):
        # Actual Flat's read-only wrapper suppresses learn/SWS by assigning
        # two instance lambdas. They are NOT inputs to native integrate.
        # Only strip these exact declared read-only wrappers from the
        # detached oracle owner; the actual observer uses the live native
        # evaluate path unchanged. Unknown callbacks remain disallowed.
        core=self.read_only_core
        if core is None:return ()
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
        if (type(core) is not ZiwagoPureSynapticDialogueOrganismV14
                or core.moe_cortex.synaptic_mesh is not self.owner
                or not getattr(core,"_evaluation_depth",0)
                or core.learning_enabled is not False):
            raise ValueError("recording requires the actual read-only Flat owner")
        methods=("learn","consolidate_sws")
        for key in methods:
            value=vars(self.owner).get(key)
            if (not isinstance(value,FunctionType)
                    or value.__module__!="ziwago.organism.flat"
                    or value.__qualname__!="ZiwagoPureSynapticDialogueOrganismV14._evaluation_context_impl.<locals>.disable.<locals>.<lambda>"):
                raise ValueError("unsupported read-only Flat wrapper")
        return methods

    @contextmanager
    def capture(self):
        if self.closed or "integrate" in vars(self.owner):
            raise ValueError("recording is single-use and exact-owner only")
        original=self.owner.integrate
        signature=inspect.signature(original)
        self.closed=True

        def observe(*args,**kwargs):
            if self.ticks>=self.limit:
                raise RuntimeError("recorded tick cap reached")
            bound=signature.bind(*args,**kwargs)
            bound.apply_defaults()
            if self._evaluation_methods()!=self.read_only_methods:
                raise RuntimeError("recorded Flat owner changed")
            before=_bare(self.owner,self.read_only_methods)
            _validate_owner(before)
            new_segment=(not self.segments or not _same(vars(before),vars(self.segments[-1].calls[-1].after))
                         or bound.arguments["tick_id"]!=before.last_tick_id+1)
            # Bound retained capture, not temporary copies/allocator/RSS.
            # For this closed geometry a native frame's tensor payload is
            # smaller than two owner copies (the maps/traces dominate).
            owner_bytes=_tensor_payload(vars(before))
            input_bytes=_tensor_payload(dict(bound.arguments))
            worst=owner_bytes*(3+int(new_segment))+input_bytes
            if worst>_MAX_RETAINED_TENSOR_BYTES-self.retained_tensor_bytes:
                raise RuntimeError("recorded tensor payload cap reached")
            # Immutable private copies, never the caller's live buffers.
            recorded=deepcopy(dict(bound.arguments))
            frame=original(*args,**kwargs)
            after=_bare(self.owner,self.read_only_methods)
            _validate_owner(after)
            saved_frame=deepcopy(frame)
            charged=(_tensor_payload(recorded)+_tensor_payload(vars(after))+
                     _tensor_payload(saved_frame)+(owner_bytes if new_segment else 0))
            if charged>_MAX_RETAINED_TENSOR_BYTES-self.retained_tensor_bytes:
                raise RuntimeError("recorded tensor payload cap exceeded")
            # Append only after a complete native frame. A failed first
            # tick of a new segment must not publish an empty segment.
            if new_segment:self.segments.append(_Segment(before,[]))
            self.segments[-1].calls.append(_Call(recorded,saved_frame,after))
            self.retained_tensor_bytes+=charged
            self.ticks+=1
            return frame
        self.owner.integrate=observe
        try:
            yield self
            if vars(self.owner).get("integrate") is not observe:
                raise RuntimeError("recording observer was displaced")
            self.capture_completed=True
        finally:
            # Observer is not checkpoint state and must never leak after
            # generation/exception; default method identity is restored.
            if vars(self.owner).get("integrate") is observe:
                del self.owner.integrate

    def report(self):
        if not self.closed or "integrate" in vars(self.owner) or not self.ticks:
            raise RuntimeError("completed capture required")
        if self._evaluation_methods()!=self.read_only_methods:
            raise RuntimeError("recorded Flat owner changed")
        r=qualify(self.segments)
        r["capture_completed"]=self.capture_completed
        r["retained_tensor_bytes"]=self.retained_tensor_bytes
        return r


def _full_frame_inputs(a,b):
    ca,cb=a["chemistry"],b["chemistry"]
    def chemical(c):
        return None if c is None else (c.phase,c.global_state,c.zone_state,c.reference_state,c.mesh_phasic_da_enabled)
    aa={k:v for k,v in a.items() if k not in ("tick_id","chemistry")}
    bb={k:v for k,v in b.items() if k not in ("tick_id","chemistry")}
    return _same(aa,bb) and _same(chemical(ca),chemical(cb))


def _effective_field_equal(a,old_frame,b,new_frame):
    # This is deliberately separate from strict full input equality.
    # Actual native outputs expose precisely the effective local/NE/release
    # gains and recurrence retention; irrelevant DA/NMDA/load differences
    # need not disqualify an otherwise constant numerical forward field.
    return (_same(a["spikes_by_zone"],b["spikes_by_zone"])
            and _same(a["zone_weights"].float().clamp_min(0.0),
                      b["zone_weights"].float().clamp_min(0.0))
            and all(_same(getattr(old_frame,k),getattr(new_frame,k)) for k in (
                "local_chemical_gain","ne_surprise_gain_by_zone",
                "global_release_gain","recurrent_retention")))


@torch.no_grad()
def qualify(segments):
    _source_guard()
    rows=[]
    for segment in segments:
        _validate_owner(segment.start)
        full=deepcopy(segment.start)
        fast=deepcopy(segment.start)
        cache=_ZoneProjection(fast)
        run=_cache_integrator(cache)
        full_ns=fast_ns=0
        held=0; effective_held=0; varying_ne=0; previous=None; previous_frame=None
        for call in segment.calls:
            kw=call.kwargs
            if previous is not None and _full_frame_inputs(previous,kw):held+=1
            if previous is not None and _effective_field_equal(previous,previous_frame,kw,call.frame):
                effective_held+=1
            previous=kw;previous_frame=call.frame
            t=perf_counter_ns()
            baseline=full.integrate(**kw)
            full_ns+=perf_counter_ns()-t
            t=perf_counter_ns()
            candidate=run(fast,**kw)
            fast_ns+=perf_counter_ns()-t
            if not _same(baseline,call.frame):
                raise AssertionError("native replay does not equal actual recorded frame")
            if not _same(baseline,candidate):
                raise AssertionError("cached raw projection changed native frame")
            _native_equal(full,call.after)
            _native_equal(full,fast)
            if not torch.equal(baseline.ne_surprise_gain_by_zone,torch.ones_like(baseline.ne_surprise_gain_by_zone)):
                varying_ne+=1
        rows.append(dict(ticks=len(segment.calls),first_tick=segment.calls[0].kwargs["tick_id"],
                         last_tick=segment.calls[-1].kwargs["tick_id"],held_adjacent=held,
                         effective_field_held_adjacent=effective_held,
                         raw_all_zone_spikes_held_adjacent=cache.dirty_by_tick.count(0),
                         neutral_ne_false_ticks=varying_ne,
                         telemetry=segment.start.collect_telemetry,
                         projected_rows=cache.rows,native_projected_rows=cache.full_rows,
                         dirty_by_tick=cache.dirty_by_tick,full_ns=full_ns,cached_ns=fast_ns))
    return dict(scope="detached native Mesh replay of actual recorded input stream; not live speed",
                native_source_sha256=NATIVE_SOURCE_SHA256,ticks=sum(r["ticks"] for r in rows),
                segments=len(rows),held_adjacent=sum(r["held_adjacent"] for r in rows),
                effective_field_held_adjacent=sum(r["effective_field_held_adjacent"] for r in rows),
                raw_all_zone_spikes_held_adjacent=sum(r["raw_all_zone_spikes_held_adjacent"] for r in rows),
                neutral_ne_false_ticks=sum(r["neutral_ne_false_ticks"] for r in rows),
                native_projected_rows=sum(r["native_projected_rows"] for r in rows),
                projected_rows=sum(r["projected_rows"] for r in rows),
                full_native_frames_and_owner_exact=True,all_ticks_executed=True,rows=rows)
