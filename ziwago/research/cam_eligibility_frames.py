"""Lossless bounded ephemeral physical mesh eligibility carriers.

Only exact observed per-tick CPU snapshots are sealed. The prediction credit
stamp pins immutable carrier identity and digest; decoding happens at the
existing native learning boundary. No recurrent state is approximated.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib,math,weakref,zlib
import numpy as np
import torch

_SCOPE=ContextVar("cam_eligibility_frames",default=None)
_MAX=32*1024*1024

@dataclass(frozen=True)
class EligibilityFrame:
    tick:int
    kind:str
    shape:tuple
    codec:str
    data:bytes
    logical_sha256:str
    carrier_sha256:str

def _sha(data):return hashlib.sha256(data).hexdigest()

def seal_eligibility(t,tick,kind):
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=torch.float32 or not t.is_contiguous()
        or not 1<=t.numel()<=_MAX//4 or type(tick) is not int or tick<0 or kind not in ("zonal","recurrent")
        or t.ndim!=(3 if kind=="zonal" else 2) or not bool(torch.isfinite(t).all())):
        raise ValueError("Bounded exact physical eligibility snapshot geometry")
    raw=t.detach().numpy().tobytes()
    # Group byte planes to compress nearby floating exponent patterns and
    # zero runs without changing any bit or tensor value.
    planes=np.frombuffer(raw,dtype=np.uint8).reshape(-1,4).T.copy().tobytes()
    compressed=zlib.compress(planes,level=1);codec="zlib-byteplane" if len(compressed)<len(raw) else "raw"
    data=compressed if codec!="raw" else raw
    return EligibilityFrame(tick,kind,tuple(t.shape),codec,data,data_sha256(t),_sha(data))

def open_eligibility(p):
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(p) is not EligibilityFrame or p.kind not in ("zonal","recurrent") or type(p.tick) is not int or p.tick<0
        or type(p.shape) is not tuple or len(p.shape)!=(3 if p.kind=="zonal" else 2) or any(type(d) is not int or d<=0 for d in p.shape)
        or not 1<=math.prod(p.shape)<=_MAX//4 or p.codec not in ("raw","zlib-byteplane") or type(p.data) is not bytes
        or len(p.data)>_MAX or _sha(p.data)!=p.carrier_sha256):
        raise ValueError("Bounded immutable exact eligibility carrier")
    n=math.prod(p.shape)*4
    if p.codec=="raw":raw=p.data
    else:
        d=zlib.decompressobj()
        try:planes=d.decompress(p.data,n+1)
        except zlib.error as exc:raise ValueError("Invalid eligibility compressed payload") from exc
        if not d.eof or d.unconsumed_tail or d.unused_data or len(planes)!=n:raise ValueError("Invalid bounded eligibility plane extent")
        raw=np.frombuffer(planes,dtype=np.uint8).reshape(4,-1).T.copy().tobytes()
    if len(raw)!=n:raise ValueError("Wrong eligibility snapshot extent")
    t=torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(p.shape)
    if data_sha256(t)!=p.logical_sha256 or not bool(torch.isfinite(t).all()):raise ValueError("Exact source eligibility logical SHA mismatch")
    return t

@contextmanager
def eligibility_frame_trial(core,*,mode,anchor_sha256,source_sha256,disposable=False,max_frames=8192):
    from .cam_stepwise import _identity
    from .cam_mesh_ternary import _SCOPE as ternary_scope
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (mode not in ("observe","packed") or disposable is not True or _SCOPE.get() is not None or ternary_scope.get() is not None
        or type(max_frames) is not int or not 1<=max_frames<=16384 or core.life.training_active or core._evaluation_depth
        or loop.w_projector.device.type!="cpu" or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256):
        raise ValueError("Exact native ephemeral eligibility scope")
    require_quiescent_prediction_credit(loop,"native eligibility carrier")
    rows=[];s=dict(core=core,loop=loop,owner=core.moe_cortex,mode=mode,rows=rows,by_tick={},max_frames=max_frames)
    token=_SCOPE.set(s)
    try:
        yield rows
        if runtime_source_sha256()!=source_sha256:raise RuntimeError("Physical eligibility source changed")
        # Some observed physical ticks legitimately have no subsequent SLL
        # teaching event. Record them as unused, not fabricated consumption.
        if len(rows)!=len(s["by_tick"]):raise RuntimeError("Physical eligibility capture receipt mismatch")
    finally:_SCOPE.reset(token)

def capture_eligibility_if_scoped(owner,tick,zonal,recurrent):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return zonal,recurrent
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_mesh_ternary import _SCOPE as ternary_scope
    if ternary_scope.get() is not None:raise ValueError("Overlapping packed eligibility and ternary identity scope")
    if zonal is None and recurrent is None:return zonal,recurrent
    c=s["core"]
    if (not c.life.training_active or c._evaluation_depth or tick!=int(c.chemistry.tick)
        or tick in s["by_tick"] or len(s["rows"])>=s["max_frames"] or owner is not c.moe_cortex):
        raise RuntimeError("Actual native physical eligibility snapshot required")
    z=seal_eligibility(zonal,tick,"zonal");r=seal_eligibility(recurrent,tick,"recurrent")
    row=dict(tick=tick,mode=s["mode"],zonal_sha256=z.logical_sha256,recurrent_sha256=r.logical_sha256,
        zonal_bytes=zonal.numel()*4,recurrent_bytes=recurrent.numel()*4,carrier_bytes=len(z.data)+len(r.data),
        codecs=[z.codec,r.codec],shapes=[z.shape,r.shape],packed_source_sha256=[z.carrier_sha256,r.carrier_sha256],
        consumed=False,sources_released=None)
    # Only weak owner references and hashes are retained for measurement; no
    # shadow full raw eligibility bank (nor even a second copy of packed bytes).
    s["by_tick"][tick]=(row,weakref.ref(zonal),weakref.ref(recurrent),id(z) if s["mode"]=="packed" else id(zonal),id(r) if s["mode"]=="packed" else id(recurrent))
    s["rows"].append(row)
    return (z,r) if s["mode"]=="packed" else (zonal,recurrent)

def eligibility_stamp_if_packed(value):
    if type(value) is not EligibilityFrame:return None
    if _sha(value.data)!=value.carrier_sha256:raise ValueError("Physical eligibility carrier content changed")
    return id(value),value.tick,value.kind,value.shape,value.codec,value.logical_sha256,value.carrier_sha256

def resolve_eligibility_if_scoped(loop,frame,zonal,recurrent):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:
        if type(zonal) is EligibilityFrame or type(recurrent) is EligibilityFrame:raise ValueError("Packed physical eligibility outside exact scope")
        return zonal,recurrent
    from ziwago.organism.trainer_handoff import data_sha256
    if zonal is None and recurrent is None:return zonal,recurrent
    p=s["by_tick"].get(frame.tick_id)
    if p is None:raise RuntimeError("Physical eligibility source tick absent")
    row,zref,rref,zid,rid=p
    if row["consumed"] or id(zonal)!=zid or id(recurrent)!=rid:raise RuntimeError("Physical eligibility identity changed or reused")
    if s["mode"]=="packed":
        if type(zonal) is not EligibilityFrame or type(recurrent) is not EligibilityFrame or (zonal.tick,recurrent.tick)!=(frame.tick_id,frame.tick_id):
            raise RuntimeError("Native packed physical eligibility tick mismatch")
        if [zonal.carrier_sha256,recurrent.carrier_sha256]!=row["packed_source_sha256"]:raise RuntimeError("Native packed receipt digest changed")
        row["sources_released"]=zref() is None and rref() is None
        from .cam_lazy_eligibility import authorize_lazy_if_scoped
        if authorize_lazy_if_scoped(loop,frame,zonal,recurrent,row):
            return zonal,recurrent
        z=open_eligibility(zonal);r=open_eligibility(recurrent)
    else:
        row["sources_released"]=zref() is None and rref() is None
        z,r=zonal,recurrent
    if data_sha256(z)!=row["zonal_sha256"] or data_sha256(r)!=row["recurrent_sha256"]:
        raise RuntimeError("Native exact physical eligibility reconstruction differs")
    row.update(consumed=True,decode_exact=True)
    if s["mode"]=="packed":
        from .cam_lazy_eligibility import track_eager_if_scoped
        track_eager_if_scoped(loop,z,r)
    return z,r
