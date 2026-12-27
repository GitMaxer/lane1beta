"""Observational F0 capture on an exclusive, disposable native evaluation branch.

No targets enter this capture. The caller owns rollback/exact anchor, input
causality, learning controls and exclusive receiver access (no concurrent or
nested capture). The temporary instance wrappers simply copy observed data.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps

import torch

from .coincidence_sll import CoincidenceLanguageLoop
from .trace_role_geometry import RoleTraceBatch, apply_native_role_gate


def _copy(value):
    return value.detach().cpu().clone()


@dataclass(frozen=True)
class NativeTraceObservation:
    # Frozen record, independently owned detached tensor storage. Treat tensors
    # as read-only; batch assembly copies again and F0 pins a content digest.
    pre_role: torch.Tensor
    post_role: torch.Tensor
    mesh_bins: torch.Tensor
    role_trace: torch.Tensor | None
    tick_ids: tuple[int, ...]
    winning: tuple[bool, ...]
    grounded: tuple[bool, ...]
    eventful: bool
    zone_frames: tuple[dict, ...] | None = None


class _Capture:
    def __init__(self):
        self._rows = []
        self._complete = False

    @property
    def observations(self):
        if not self._complete:
            raise RuntimeError("Capture not successfully completed")
        return tuple(self._rows)


def _require_receiver(loop, mode):
    if (type(loop) is not CoincidenceLanguageLoop or loop.architecture_id != loop.ARCHITECTURE
            or loop.d_features != 516 or loop.temporal_bins != 4
            or loop.mesh_vector_dim != 256 or loop.trace_control != "native"
            or loop.mode != "normal" or mode not in (None, "normal")):
        raise ValueError("Capture requires normal native coincidence-v1 516D receiver")


def _frame_evidence_reference(loop, out):
    frames = tuple(getattr(out, "zone_event_frames", ()))
    if not frames:
        raise ValueError("Missing physical event frames")
    ids, winning, grounded = [], [], []
    z, n = loop.moe_cortex.n_columns, loop.mesh_population_size
    for frame in frames:
        tick = getattr(frame, "tick_id", None)
        source = getattr(frame, "mesh_final_source", None)
        spikes = getattr(frame, "spikes_by_zone", None)
        activity = getattr(frame, "mesh_activity", None)
        if type(tick) is not int or tick < 0 or (ids and tick <= ids[-1]):
            raise ValueError("Invalid physical tick chronology")
        if (not torch.is_tensor(source) or source.shape != (1,n)
                or source.dtype not in (torch.int32, torch.int64)
                or bool(((source < -2) | (source >= z)).any())
                or not torch.is_tensor(spikes) or spikes.shape != (z,1,n)
                or source.device != spikes.device or not bool(torch.isfinite(spikes).all())
                or not torch.is_tensor(activity) or activity.shape != source.shape
                or activity.device != source.device or not bool(torch.isfinite(activity).all())
                or bool((activity < 0).any())
                or not bool(((spikes == 0) | (spikes == 1)).all())
                or not torch.equal(activity > 0, source != -1)):
            raise ValueError("Missing or invalid final Mesh source/raster/activity evidence")
        zones = source[0, source[0] >= 0].long()
        active = bool(zones.numel())
        supported = active and bool((spikes[:,0] > 0).any(1)[zones].all())
        if active and not supported:
            raise ValueError("Final winner lacks same-tick cortical grounding")
        ids.append(tick); winning.append(active); grounded.append(supported)
    return tuple(ids), tuple(winning), tuple(grounded)


def _frame_evidence_packed(loop, out):
    """Batch physical-frame validation without altering native evidence.

    Dense, homogeneous frame tensors use one bounded host copy per chunk.
    Any malformed/heterogeneous input or rejected data take the original
    sequential path, preserving its validation/error ordering. No persistent
    cache, owner mutation or inference arithmetic is introduced.
    """
    frames = tuple(getattr(out, "zone_event_frames", ()))
    from types import SimpleNamespace
    def fallback():
        return _frame_evidence_reference(loop, SimpleNamespace(zone_event_frames=frames))
    if not frames:
        return fallback()
    z, n = loop.moe_cortex.n_columns, loop.mesh_population_size
    if z < 1:
        return fallback()

    # Plain, real tensors with identical per-field signatures are the native
    # path. Leave unusual layouts/dtypes/devices to the original validator.
    real_dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16,
                   torch.int32, torch.int64, torch.float16, torch.bfloat16,
                   torch.float32, torch.float64)
    ids, winning, grounded = [], [], []
    signature = None
    for start in range(0, len(frames), 64):
        sources, rasters, activities = [], [], []
        for frame in frames[start:start + 64]:
            tick = getattr(frame, "tick_id", None)
            tensors = (getattr(frame, "mesh_final_source", None),
                       getattr(frame, "spikes_by_zone", None),
                       getattr(frame, "mesh_activity", None))
            if (type(tick) is not int or tick < 0 or (ids and tick <= ids[-1])
                    or any(type(t) is not torch.Tensor or t.layout != torch.strided
                           or t.dtype not in real_dtypes for t in tensors)):
                return fallback()
            source, spikes, activity = tensors
            if (source.shape != (1, n) or source.dtype not in (torch.int32, torch.int64)
                    or spikes.shape != (z, 1, n) or activity.shape != source.shape
                    or spikes.device != source.device or activity.device != source.device
                    or source.device.type not in ("cpu", "cuda")):
                return fallback()
            sig = tuple((t.device, t.dtype) for t in tensors)
            if signature is not None and sig != signature:
                return fallback()
            signature = sig
            ids.append(tick)
            sources.append(source[0])
            rasters.append(spikes[:, 0])
            activities.append(activity[0])
        with torch.no_grad():
            source = torch.stack(sources)
            spikes = torch.stack(rasters)
            activity = torch.stack(activities)
            valid = (((source >= -2) & (source < z)).all(1)
                     & torch.isfinite(spikes).all(dim=(1, 2))
                     & torch.isfinite(activity).all(1)
                     & (activity >= 0).all(1)
                     & ((spikes == 0) | (spikes == 1)).all(dim=(1, 2))
                     & ((activity > 0) == (source != -1)).all(1))
            chosen = source >= 0
            active = chosen.any(1)
            zone_support = (spikes > 0).any(2)
            # Clamping is only for a safe gather on malformed input; the
            # original range check above still rejects every invalid source.
            selected_support = zone_support.gather(1, source.clamp(0, z - 1).long())
            supported = active & ((~chosen) | selected_support).all(1)
            flags = torch.stack((valid, active, supported), dim=1).detach().cpu().tolist()
        for ok, active_flag, support_flag in flags:
            if not ok or (active_flag and not support_flag):
                return fallback()
            winning.append(active_flag)
            grounded.append(support_flag)
    return tuple(ids), tuple(winning), tuple(grounded)


# Production capture remains on the existing validator until the packed
# CUDA arm has passed exact G3 preflight and demonstrated a benefit.
_frame_evidence = _frame_evidence_reference


def _zone_frame_rows_reference(loop,out):
    """Physical per-tick evidence; never infer exposure from spike nonzero."""
    result=[]
    z=loop.moe_cortex.n_columns;n=loop.mesh_population_size
    for frame in out.zone_event_frames:
        ids=frame.active_zone_ids;spikes=frame.spikes_by_zone
        aff=frame.zone_afferents;router=frame.router_input;chem=frame.chemistry
        if (not isinstance(ids,tuple) or not ids or len(set(ids))!=len(ids)
            or any(type(i) is not int or not 0<=i<z for i in ids)
            or spikes.shape!=(z,1,n) or not bool(((spikes==0)|(spikes==1)).all())
            or not torch.is_tensor(aff) or aff.shape!=(z,1,64) or not bool(torch.isfinite(aff).all())
            or not torch.is_tensor(router) or router.shape!=(1,64) or not bool(torch.isfinite(router).all())
            or chem is None or chem.tick_id!=frame.tick_id or not isinstance(chem.phase,str)):
            raise ValueError('Missing physical zone exposure/input provenance')
        exposure=torch.zeros(z,dtype=torch.bool,device=spikes.device);exposure[list(ids)]=True
        if bool(spikes[~exposure].count_nonzero()) or bool(aff[~exposure].count_nonzero()):
            raise ValueError('Dormant zone has contradictory physical evidence')
        result.append({'tick_id':frame.tick_id,'phase':chem.phase,'exposed':_copy(exposure),
                       'spikes':_copy(spikes[:,0].bool()),'zone_afferents':_copy(aff[:,0]),
                       'router_input':_copy(router[0])})
    return tuple(result)


def _zone_frame_rows_batch(loop,frames):
    z=loop.moe_cortex.n_columns;n=loop.mesh_population_size
    if not frames:return ()
    masks=[];ss=[];aa=[];uu=[];signature=None
    for frame in frames:
        ids=frame.active_zone_ids;spikes=frame.spikes_by_zone
        aff=frame.zone_afferents;router=frame.router_input;chem=frame.chemistry
        if (not isinstance(ids,tuple) or not ids or len(set(ids))!=len(ids)
            or any(type(i) is not int or not 0<=i<z for i in ids)
            or not torch.is_tensor(spikes) or spikes.shape!=(z,1,n)
            or not torch.is_tensor(aff) or aff.shape!=(z,1,64)
            or not torch.is_tensor(router) or router.shape!=(1,64)
            or chem is None or chem.tick_id!=frame.tick_id or not isinstance(chem.phase,str)):
            raise ValueError('Missing physical zone exposure/input provenance')
        sig=(spikes.device,spikes.dtype,aff.device,aff.dtype,router.device,router.dtype)
        if (signature is not None and sig!=signature) or spikes.device!=aff.device or router.device!=spikes.device:
            from types import SimpleNamespace
            return _zone_frame_rows_reference(loop,SimpleNamespace(zone_event_frames=frames))
        signature=sig
        mask=[False]*z
        for i in ids:mask[i]=True
        masks.append(mask);ss.append(spikes[:,0]);aa.append(aff[:,0]);uu.append(router[0])
    mask=torch.tensor(masks,dtype=torch.bool);sp=torch.stack(ss);a=torch.stack(aa);u=torch.stack(uu)
    dormant=(~mask.to(sp.device))[...,None]
    valid=torch.stack((((sp==0)|(sp==1)).all(),torch.isfinite(a).all(),torch.isfinite(u).all(),
                       ~((sp!=0)&dormant).any(),~((a!=0)&dormant).any()))
    v=valid.detach().cpu().tolist()
    if not all(v[:3]):raise ValueError('Missing physical zone exposure/input provenance')
    if not all(v[3:]):raise ValueError('Dormant zone has contradictory physical evidence')
    sp=sp.bool().detach().cpu();a=a.detach().cpu();u=u.detach().cpu()
    return tuple({'tick_id':f.tick_id,'phase':f.chemistry.phase,'exposed':mask[i].clone(),
                  'spikes':sp[i].clone(),'zone_afferents':a[i].clone(),'router_input':u[i].clone()}
                 for i,f in enumerate(frames))


def _zone_frame_rows(loop,out):
    """Bounded batched validation/copy preserving the original evidence schema."""
    frames=tuple(out.zone_event_frames)
    return tuple(row for start in range(0,len(frames),64)
                 for row in _zone_frame_rows_batch(loop,frames[start:start+64]))


def validate_zonal_destination_support(loop,out):
    """Check actual positive incoming sparse edge to each native zonal winner.

    Call only on a read-only dwell with immutable Mesh support. This tests
    structural support, not exact magnitude or recurrent-source causality.
    """
    mesh=loop.moe_cortex.synaptic_mesh;z=loop.moe_cortex.n_columns;n=loop.mesh_population_size
    targets=mesh.zone_targets;weights=mesh.zone_connection_weights
    if (targets.ndim!=3 or targets.shape[:2]!=(z,n) or targets.shape!=weights.shape or targets.dtype not in (torch.int32,torch.int64)
        or bool(((targets<0)|(targets>=n)).any()) or not bool(torch.isfinite(weights).all()) or bool((weights<0).any())):
        raise ValueError('Invalid native Mesh structural evidence')
    for frame in out.zone_event_frames:
        src=frame.mesh_final_source[0];act=frame.mesh_activity[0];spikes=frame.spikes_by_zone[:,0]
        if targets.device!=src.device or weights.device!=src.device or not bool(torch.equal(act>0,src!=-1)):
            raise ValueError('Mesh final source/activity mismatch')
        chosen=src>=0
        if not bool(chosen.any()):continue
        incoming=((spikes[:,:,None]>0)&(weights>0)).to(torch.int32)
        support=torch.zeros((z,n),dtype=torch.int32,device=src.device)
        support.scatter_add_(1,targets.reshape(z,-1).long(),incoming.reshape(z,-1))
        winner_z=src[chosen].long();winner_x=torch.arange(n,device=src.device)[chosen]
        if not bool((support[winner_z,winner_x]>0).all()):
            raise ValueError('Mesh destination lacks same-tick cortical edge support')


@contextmanager
def capture_native_observations(loop, *, capture_zones=False,max_zone_cells=8388608,verify_destination_support=False,packed_frame_evidence=False):
    """Wrap one or more complete native cortical feature calls; restore on exit.

    Must be used solely around caller-owned evaluation (learning disabled when
    features execute). Exceptions poison the entire capture, including those
    intercepted by the callback. A silence call has zero _event_code invocations.
    The packed-frame arm is explicitly experimental and defaults to False;
    native GPU parity/performance must be demonstrated before adoption.
    """
    _require_receiver(loop, None)
    if type(capture_zones) is not bool or type(verify_destination_support) is not bool or type(max_zone_cells) is not int or max_zone_cells<1:
        raise ValueError('Invalid native zone capture budget')
    if type(packed_frame_evidence) is not bool:
        raise ValueError("Invalid experimental packed frame evidence option")
    frame_validator = _frame_evidence_packed if packed_frame_evidence else _frame_evidence
    zone_cells=0
    if getattr(loop.cortical_features, "_f0_capture_wrapper", False):
        raise RuntimeError("Nested capture of the same receiver")
    cap = _Capture()
    methods = ("_event_code", "cortical_features")
    old_attrs = {name: vars(loop)[name] for name in methods if name in vars(loop)}
    event_code, features = loop._event_code, loop.cortical_features
    pending = None
    failed = False

    @wraps(event_code)
    def observe_event(*args, **kwargs):
        nonlocal failed
        try:
            if pending is None or pending:
                raise RuntimeError("Unpaired or multiple native event-code calls")
            result = event_code(*args, **kwargs)
            pending.append(_copy(result))
            return result
        except BaseException:
            failed = True
            raise

    @wraps(features)
    def observe_features(out, mode=None):
        nonlocal pending, failed, zone_cells
        try:
            if pending is not None or failed:
                raise RuntimeError("Reentrant or failed native capture")
            _require_receiver(loop, mode)
            if loop.learning_enabled:
                raise ValueError("Capture requires native evaluation with learning disabled")
            ids, winning, grounded = frame_validator(loop, out)
            if verify_destination_support:validate_zonal_destination_support(loop,out)
            zone_rows=None
            if capture_zones:
                zone_cells+=len(ids)*loop.moe_cortex.n_columns*loop.mesh_population_size
                if zone_cells>max_zone_cells:raise ValueError('Physical zone capture budget exceeded')
                zone_rows=_zone_frame_rows(loop,out)
            trace = loop._active_role_aligned_trace
            role = None if trace is None else _copy(trace)
            pending = []
            post = features(out, mode=mode)
            _require_receiver(loop, mode)
            if tuple(loop.last_mesh_vector_tick_ids) != ids:
                raise ValueError("Native Mesh clock differs from captured physical frames")
            eventful = loop.last_spike_nonzero
            if type(eventful) is not bool or eventful != any(winning) or len(pending) != int(eventful):
                raise ValueError("Native event-code pairing or final winner gate mismatch")
            post_copy, bins = _copy(post), _copy(loop.last_mesh_vector_bins)
            pre = pending[0] if eventful else torch.zeros_like(post_copy)
            if pre.shape != (516,) or post_copy.shape != (516,) or bins.shape != (4,256):
                raise ValueError("Unsupported native feature/bin geometry")
            if not all(torch.is_floating_point(x) and bool(torch.isfinite(x).all()) for x in (pre, post_copy, bins)):
                raise ValueError("Nonfinite native feature/bin capture")
            if role is not None:
                if role.shape not in ((8,256),(2048,)):
                    raise ValueError("Unsupported native role evidence")
                role = role.reshape(8,256)
            native_role = RoleTraceBatch(bins, torch.tensor(eventful), role)
            expected = apply_native_role_gate(pre, native_role)
            if (not torch.allclose(post_copy, expected, rtol=2e-6, atol=2e-7)
                    or (not eventful and (bool(post_copy.count_nonzero()) or bool(bins.count_nonzero())))
                    or (eventful and (not bool(pre.count_nonzero()) or not bool(bins.count_nonzero())))):
                raise ValueError("Inconsistent captured pre/post event or silence evidence")
            cap._rows.append(NativeTraceObservation(pre,post_copy,bins,role,ids,winning,grounded,eventful,zone_rows))
            return post
        except BaseException:
            failed = True
            raise
        finally:
            pending = None

    observe_features._f0_capture_wrapper = True
    try:
        loop._event_code = observe_event
        loop.cortical_features = observe_features
        yield cap
        if failed or pending is not None or not cap._rows:
            raise RuntimeError("Incomplete, unpaired or failed native capture")
        cap._complete = True
    finally:
        for name in methods:
            if name in old_attrs:
                setattr(loop,name,old_attrs[name])
            elif name in vars(loop):
                delattr(loop,name)


def _tick_matrices_reference(rows, ticks):
    n=len(rows)
    tick_ids = torch.full((n,ticks),-1,dtype=torch.long)
    winning = torch.zeros(n,ticks,dtype=torch.bool)
    grounded = torch.zeros_like(winning)
    for i,r in enumerate(rows):
        length=len(r.tick_ids)
        tick_ids[i,:length] = torch.tensor(r.tick_ids)
        winning[i,:length] = torch.tensor(r.winning)
        grounded[i,:length] = torch.tensor(r.grounded)
    return tick_ids,winning,grounded


def _tick_matrices(rows, ticks):
    """Pack ordinary physical evidence metadata without per-row Torch writes.

    Capture produces tuples of plain int tick IDs and bool flags. Keep the
    exact legacy conversion path for unusual externally constructed rows,
    including malformed lengths and overflowing/noncanonical scalar types.
    No sorting, fabricated tick evidence, or observation-state change.
    """
    # Bound padded Python metadata to the ordinary frozen replay cell budget.
    # Very large ragged or malformed requests retain the existing loop.
    if not rows or type(ticks) is not int or ticks<0 or len(rows)*ticks>262144:
        return _tick_matrices_reference(rows,ticks)
    for r in rows:
        length=len(r.tick_ids)
        if (type(r.tick_ids) is not tuple or type(r.winning) is not tuple
                or type(r.grounded) is not tuple or len(r.winning)!=length
                or len(r.grounded)!=length or length>ticks
                or any(type(t) is not int or not -(1<<63)<=t<(1<<63) for t in r.tick_ids)
                or any(type(v) is not bool for v in r.winning)
                or any(type(v) is not bool for v in r.grounded)):
            return _tick_matrices_reference(rows,ticks)
    # Match the three original output dtypes/default-device policy. The
    # resulting tensors own their data; no state or new runtime cache is kept.
    tick_ids=torch.tensor([r.tick_ids+(-1,)*(ticks-len(r.tick_ids)) for r in rows],dtype=torch.long)
    winning=torch.tensor([r.winning+(False,)*(ticks-len(r.winning)) for r in rows],dtype=torch.bool)
    grounded=torch.tensor([r.grounded+(False,)*(ticks-len(r.grounded)) for r in rows],dtype=torch.bool)
    return tick_ids,winning,grounded


def observations_to_frozen_replay(observations, *, case_ids, family_ids, targets, foils=None, foil_mask=None, eos_class=None):
    """Attach independent labels/IDs only after observation, re-copy all tensors."""
    from ziwago.cortex.trace_frozen_replay import FrozenReplayBatch
    rows = tuple(observations)
    if not rows or any(not isinstance(row,NativeTraceObservation) for row in rows):
        raise ValueError("Require completed native trace observations")
    # Validate raw observation metadata before any tensor assignment. The
    # historical fallback permits singleton broadcasting and dtype coercion,
    # neither of which may manufacture a physical tick's observation.
    for r in rows:
        if (type(r.tick_ids) is not tuple or not r.tick_ids
                or type(r.winning) is not tuple or type(r.grounded) is not tuple
                or len(r.tick_ids) != len(r.winning) or len(r.tick_ids) != len(r.grounded)
                or any(type(t) is not int or not 0 <= t < (1 << 63) for t in r.tick_ids)
                or any(a >= b for a, b in zip(r.tick_ids, r.tick_ids[1:]))
                or any(type(v) is not bool for v in (*r.winning, *r.grounded))
                or r.winning != r.grounded
                or type(r.eventful) is not bool or r.eventful != any(r.winning)):
            raise ValueError("Invalid physical tick observation metadata")
    n, ticks = len(rows), max(len(r.tick_ids) for r in rows)
    if (not torch.is_tensor(targets) or targets.dtype != torch.long or targets.shape != (n,)
            or len(case_ids) != n or len(family_ids) != n):
        raise ValueError("Require independent token targets and IDs per observation")
    tick_ids,winning,grounded = _tick_matrices(rows,ticks)
    presence = torch.tensor([r.role_trace is not None for r in rows])
    role = (torch.stack([r.role_trace if r.role_trace is not None else r.pre_role.new_zeros(8,256)
                         for r in rows]) if bool(presence.any()) else None)
    return FrozenReplayBatch(tuple(case_ids),tuple(family_ids),torch.stack([r.pre_role for r in rows]),
        RoleTraceBatch(torch.stack([r.mesh_bins for r in rows]),torch.tensor([r.eventful for r in rows]),
                       role,role_present=presence),
        torch.stack([r.post_role for r in rows]),tick_ids,winning,grounded,_copy(targets),
        None if foils is None else _copy(foils),None if foil_mask is None else _copy(foil_mask),
        None if eos_class is None else _copy(eos_class))
