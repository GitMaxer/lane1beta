"""Experimental packed ternary mesh credit at actual native physical frames.

Residual reset per dwell, preserving eventless zero rows. The compact wire is
actually encoded and decoded before the existing dense native mesh learner.
No claim of storage/runtime savings for the entire organism.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch

_SCOPE=ContextVar("cam_mesh_ternary",default=None)

@dataclass(frozen=True)
class TernaryFrame:
    rows:int
    cols:int
    scale:float
    data:bytes

def _admit(x):
    if (type(x) is not torch.Tensor or x.device.type!="cpu" or x.dtype!=torch.float32 or x.ndim!=2
        or not 1<=x.shape[0]<=256 or not 1<=x.shape[1]<=8192 or not bool(torch.isfinite(x).all())):
        raise ValueError("Bounded finite time-resolved native float32 credit")

def encode_ternary(x,*,feedback=True):
    _admit(x)
    if type(feedback) is not bool:raise ValueError("Explicit ternary feedback policy")
    scale=float(x.abs().max());residual=torch.zeros(x.shape[1],dtype=torch.float64);codes=[]
    for row in x.double():
        if not bool(row.any()) or scale==0:
            codes.append(torch.zeros_like(row,dtype=torch.uint8));continue
        y=row+residual if feedback else row
        q=torch.where(y>=scale*.5,torch.ones_like(y),torch.where(y<=-scale*.5,-torch.ones_like(y),torch.zeros_like(y)))
        if feedback:residual=y-scale*q
        codes.append(torch.where(q>0,1,torch.where(q<0,2,0)).to(torch.uint8))
    flat=torch.stack(codes).flatten();pad=(-len(flat))%4
    if pad:flat=torch.cat((flat,torch.zeros(pad,dtype=torch.uint8)))
    packed=(flat[0::4]|(flat[1::4]<<2)|(flat[2::4]<<4)|(flat[3::4]<<6)).numpy().tobytes()
    return TernaryFrame(x.shape[0],x.shape[1],scale,packed)

def decode_ternary(frame):
    if (type(frame) is not TernaryFrame or type(frame.rows) is not int or type(frame.cols) is not int
        or not 1<=frame.rows<=256 or not 1<=frame.cols<=8192 or type(frame.scale) is not float or not math.isfinite(frame.scale)
        or frame.scale<0 or type(frame.data) is not bytes or len(frame.data)!=(frame.rows*frame.cols+3)//4):
        raise ValueError("Bounded exact ternary credit frame")
    packed=torch.frombuffer(bytearray(frame.data),dtype=torch.uint8)
    code=torch.stack(tuple((packed>>i)&3 for i in (0,2,4,6)),dim=1).flatten();n=frame.rows*frame.cols
    if bool((code[:n]==3).any()) or bool(code[n:].any()) or (frame.scale==0 and bool(code[:n].any())):
        raise ValueError("Invalid ternary code or padding")
    out=(code[:n]==1).float()-(code[:n]==2).float()
    return (out*frame.scale).reshape(frame.rows,frame.cols)

@contextmanager
def mesh_ternary_trial(core,*,mode,anchor_sha256,source_sha256,disposable=False,max_calls=1024):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (mode not in ("observe","stateless","feedback") or disposable is not True or _SCOPE.get() is not None
        or type(max_calls) is not int or not 1<=max_calls<=2048 or core.life.training_active or core._evaluation_depth
        or loop.w_projector.device.type!="cpu" or _identity(core)!=anchor_sha256 or source_sha256!=runtime_source_sha256()):
        raise ValueError("Exact bounded physical mesh ternary scope")
    require_quiescent_prediction_credit(loop,"ternary physical mesh credit")
    rows=[];s=dict(core=core,loop=loop,mesh=core.moe_cortex.synaptic_mesh,mode=mode,rows=rows,pending=None,max_calls=max_calls)
    token=_SCOPE.set(s)
    try:
        yield rows
        if s["pending"] is not None or runtime_source_sha256()!=source_sha256:
            raise RuntimeError("Incomplete native physical mesh credit")
    finally:_SCOPE.reset(token)

def _native_delta(mesh,credit,zonal,recurrent,samples,denominator,mod,base_z,base_r):
    # Independent detached native rule including nonstructural row rejection
    # and renormalization; this is a diagnostic proposal, not owner mutation.
    dz=torch.zeros_like(base_z);dr=torch.zeros_like(base_r)
    for i,(v,z,r,s) in enumerate(zip(credit,zonal,recurrent,samples,strict=True)):
        da=max(.25,min(2.,.5+s.da_phasic))
        zcredit=v[mesh.zone_targets];rcredit=v[mesh.recurrent_targets]
        dz.add_(mesh.learning_rate*mod*da*z*zcredit,alpha=1./denominator)
        dr.add_(mesh.learning_rate*mod*da*s.nmda_gain*r*rcredit,alpha=1./denominator)
    def apply(w,d):
        d=d*w.gt(0.);p=(w+d).clamp(0.,1.);p=torch.where(((w>0)&(p<=0)).any(dim=-1,keepdim=True),w,p)
        sm=p.sum(dim=-1,keepdim=True);return torch.where(sm>1e-8,p/sm.clamp_min(1e-8),p)
    return apply(base_z,dz),apply(base_r,dr)

def mesh_ternary_before_if_scoped(loop,credit,frames,indices,zonal,recurrent,samples,mod):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return credit
    from ziwago.organism.trainer_handoff import data_sha256
    c=s["core"];m=s["mesh"];_admit(credit)
    if (c.spiking_language_loop is not loop or c.moe_cortex.synaptic_mesh is not m or not c.life.training_active
        or s["pending"] is not None or len(s["rows"])>=s["max_calls"] or len(indices)!=len(credit)
        or len(samples)!=len(credit) or len(zonal)!=len(credit) or len(recurrent)!=len(credit)):
        raise RuntimeError("Actual native physical credit receipt required")
    ticks=[]
    for i,z,r,p in zip(indices,zonal,recurrent,samples,strict=True):
        f=frames[i];ticks.append(f.tick_id)
        if f.mesh_zonal_eligibility is not z or f.mesh_recurrent_eligibility is not r or p.tick_id!=f.tick_id:
            raise RuntimeError("Actual tick-aligned eligibility ownership mismatch")
    if ticks!=sorted(set(ticks)) or ticks[-1]>int(c.chemistry.tick):raise RuntimeError("Actual physical credit clock mismatch")
    mode=s["mode"];wire=encode_ternary(credit,feedback=mode=="feedback")
    decoded=decode_ternary(wire);used=credit if mode=="observe" else decoded
    from .cam_mesh_weighted_certificate import weighted_transport_if_scoped
    used=weighted_transport_if_scoped(loop,credit,used,wire,frames,indices,zonal,recurrent,samples,mod)
    if bool((credit.abs().sum(dim=1)==0).logical_and(used.abs().sum(dim=1)!=0).any()):
        raise RuntimeError("Ternary transport invented credit in absent event row")
    base_z=m.zone_connection_weights.clone();base_r=m.recurrent_connection_weights.clone()
    dense_z,dense_r=_native_delta(m,credit,zonal,recurrent,samples,loop.temporal_bins,mod,base_z,base_r)
    used_z,used_r=_native_delta(m,used,zonal,recurrent,samples,loop.temporal_bins,mod,base_z,base_r)
    cumulative=(credit.double()-used.double()).cumsum(0)
    if mode=="feedback" and float(cumulative.abs().max())>wire.scale*.5+1e-12:
        raise RuntimeError("Cumulative quantization error exceeded exact bound")
    s["pending"]=(dict(mode=mode,ticks=ticks,raw=credit.tolist(),used=used.tolist(),scale=wire.scale,wire_hex=wire.data.hex(),
        dense_bytes=credit.numel()*4,wire_bytes=len(wire.data)+4,used_nonzero=int(used.count_nonzero()),
        raw_nonzero=int(credit.count_nonzero()),cumulative_error=float(cumulative.abs().max()),physical_ticks_added=0,
        raw_sha256=data_sha256(credit),used_sha256=data_sha256(used),actual_base_sha256=data_sha256([base_z,base_r]),
        expected_used_sha256=data_sha256([used_z,used_r]),dense_proposal_sha256=data_sha256([dense_z,dense_r]),
        dense_vs_used_weight_drift=float(torch.sqrt((dense_z-used_z).square().sum()+(dense_r-used_r).square().sum()))),
        m.total_updates,int(c.chemistry.tick),base_z,base_r,used_z,used_r)
    return used

def mesh_ternary_finish_if_scoped(loop,result):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return
    from ziwago.organism.trainer_handoff import data_sha256
    m=s["mesh"];c=s["core"];pending=s["pending"]
    if pending is None:raise RuntimeError("Missing physical ternary native write")
    row,updates,clock,bz,br,uz,ur=pending
    if int(c.chemistry.tick)!=clock or m.total_updates!=updates+1 or not torch.equal(m.zone_connection_weights,uz) or not torch.equal(m.recurrent_connection_weights,ur):
        raise RuntimeError("Native physical mesh write did not match independent proposal")
    norm=float(torch.sqrt((m.zone_connection_weights-bz).square().sum()+(m.recurrent_connection_weights-br).square().sum()))
    if norm!=result:raise RuntimeError("Native mesh applied delta mismatch")
    row.update(native_update_norm=norm,actual_after_sha256=data_sha256([m.zone_connection_weights,m.recurrent_connection_weights]))
    s["rows"].append(row);s["pending"]=None
