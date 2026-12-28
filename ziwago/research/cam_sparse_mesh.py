"""Experimental native exact sparse support arithmetic for Mesh credit."""
from contextlib import contextmanager
from contextvars import ContextVar
import math,time
import torch

_SCOPE=ContextVar("cam_sparse_mesh",default=None)

@contextmanager
def sparse_mesh_trial(core,*,mode,anchor_sha256,source_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_mesh_ternary import _SCOPE as ternary
    from .cam_eligibility_frames import _SCOPE as packed
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    m=core.moe_cortex.synaptic_mesh
    if (mode not in ("observe","sparse") or disposable is not True or _SCOPE.get() is not None
        or ternary.get() is not None or packed.get() is not None or core.life.training_active or core._evaluation_depth
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or m.zone_connection_weights.device.type!="cpu" or m.zone_connection_weights.dtype!=torch.float32):
        raise ValueError("Exact disposable native sparse Mesh scope")
    rows=[];s=dict(mesh=m,core=core,mode=mode,rows=rows,pending=None)
    token=_SCOPE.set(s)
    try:
        yield rows
        if s["pending"] is not None or runtime_source_sha256()!=source_sha256:raise RuntimeError("Incomplete native sparse Mesh call")
    finally:_SCOPE.reset(token)

def sparse_mesh_begin_if_scoped(mesh,delta,recurrent,credit,samples,denom,base,rbase):
    s=_SCOPE.get()
    if s is None or s["mesh"] is not mesh:return False
    if (not s["core"].life.training_active or s["pending"] is not None or samples is None or len(samples)!=len(credit)
        or type(denom) is not int or denom<=0 or len(s["rows"])>=4096):raise ValueError("Actual time-resolved sparse Mesh credit required")
    from ziwago.organism.trainer_handoff import data_sha256
    s["pending"]=dict(tick_ids=[r.tick_id for r in samples],rows=[],delta_id=id(delta),recurrent_id=id(recurrent),denominator=denom,
        base_sha256=data_sha256(base),recurrent_base_sha256=data_sha256(rbase),started_ns=time.perf_counter_ns())
    return True

def sparse_add(delta,trace,credit,scalar,denominator,*,sparse):
    # Such an explicit bounded CPU fixture has no possible FP32 overflow:
    # scalar, trace, credit each <=1e6, product <=1e18, maximum dwell<=4096.
    if (delta.shape!=trace.shape or delta.shape!=credit.shape or delta.dtype!=torch.float32 or trace.dtype!=torch.float32 or credit.dtype!=torch.float32
        or not all(t.device.type=="cpu" and t.is_contiguous() for t in (delta,trace,credit))
        or not math.isfinite(float(scalar)) or abs(scalar)>1e6
        or not bool(torch.isfinite(trace).all() and torch.isfinite(credit).all())
        or float(trace.abs().max())>1e6 or float(credit.abs().max())>1e6 or not 1<=denominator<=4096):
        raise ValueError("Bounded finite dense-source support required")
    indices=(trace.ne(0)&credit.ne(0)).flatten().nonzero().flatten()
    if sparse and len(indices):
        d=delta.flatten();old=d[indices];old.add_(scalar*trace.flatten()[indices]*credit.flatten()[indices],alpha=1./denominator);d[indices]=old
    # delta begins +0 and skipped products are ±0, so no change under
    # round-to-nearest accumulation; actual raw proposal hashes still audited.
    return int(indices.numel())

def sparse_mesh_tick_if_scoped(mesh,delta,rdelta,z,r,zc,rc,scalar,rscalar,denominator,sample):
    s=_SCOPE.get()
    if s is None or s["mesh"] is not mesh:return False
    p=s["pending"]
    if (p is None or (p["delta_id"],p["recurrent_id"])!=(id(delta),id(rdelta)) or p["denominator"]!=denominator
        or sample is None or len(p["rows"])>=len(p["tick_ids"]) or sample.tick_id!=p["tick_ids"][len(p["rows"])]):
        raise RuntimeError("Actual native sparse Mesh tick identity")
    from ziwago.organism.trainer_handoff import data_sha256
    use=s["mode"]=="sparse"
    nz=sparse_add(delta,z,zc,scalar,denominator,sparse=use);nr=sparse_add(rdelta,r,rc,rscalar,denominator,sparse=use)
    p["rows"].append(dict(tick=sample.tick_id,zonal_edges=z.numel(),recurrent_edges=r.numel(),zonal_nonzero=nz,recurrent_nonzero=nr,
       source_sha256=data_sha256([z,r,zc,rc]),scalar=scalar,recurrent_scalar=rscalar))
    return use

def sparse_mesh_proposal_if_scoped(mesh,delta,rdelta):
    s=_SCOPE.get()
    if s is None or s["mesh"] is not mesh:return
    p=s["pending"]
    if p is None or (p["delta_id"],p["recurrent_id"])!=(id(delta),id(rdelta)) or len(p["rows"])!=len(p["tick_ids"]):
        raise RuntimeError("Actual native sparse proposal extent")
    from ziwago.organism.trainer_handoff import data_sha256
    p.update(raw_zonal_sha256=data_sha256(delta),raw_recurrent_sha256=data_sha256(rdelta))

def sparse_mesh_finish_if_scoped(mesh):
    s=_SCOPE.get()
    if s is None or s["mesh"] is not mesh:return
    p=s["pending"]
    if p is None or "raw_zonal_sha256" not in p:raise RuntimeError("Incomplete sparse proposal receipt")
    from ziwago.organism.trainer_handoff import data_sha256
    elapsed=time.perf_counter_ns()-p.pop("started_ns")
    p.pop("delta_id");p.pop("recurrent_id")
    p.update(zonal_after_sha256=data_sha256(mesh.zone_connection_weights),recurrent_after_sha256=data_sha256(mesh.recurrent_connection_weights),
        update_norm=mesh.last_update_norm,elapsed_ns=elapsed)
    s["rows"].append(p);s["pending"]=None
