"""Experimental native exact lazy decoding at the existing Mesh tick update.

Only LVIII's already authenticated immutable packed frame owner is accepted.
No change to the native sequential delta accumulation.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import weakref
import torch

_SCOPE=ContextVar("cam_lazy_eligibility",default=None)

@contextmanager
def lazy_eligibility_trial(core,*,mode,disposable=False):
    from .cam_eligibility_frames import _SCOPE as carrier
    p=carrier.get()
    if (mode not in ("eager","lazy") or disposable is not True or _SCOPE.get() is not None
        or p is None or p["core"] is not core or p["mode"]!="packed" or p["rows"]):
        raise ValueError("Explicit nested native packed physical eligibility scope")
    report=dict(mode=mode,decoded_pairs=0,peak_live_decoded_bytes=0,peak_live_decoded_tensors=0,authorized_pairs=0)
    s=dict(core=core,loop=core.spiking_language_loop,mesh=core.moe_cortex.synaptic_mesh,carrier=p,report=report,refs=[],authorized={})
    token=_SCOPE.set(s)
    try:
        yield report
        report["authorized_but_not_decoded"]=len(s["authorized"])
        report["live_decoded_bytes_at_exit"]=sum(n for ref,n in s["refs"] if ref() is not None)
        if report["decoded_pairs"]!=sum(r["consumed"] for r in p["rows"]):
            raise RuntimeError("Physical eligibility decode count mismatch")
    finally:_SCOPE.reset(token)

def _track(s,z,r):
    s["refs"]=[(ref,n) for ref,n in s["refs"] if ref() is not None]
    s["refs"] += [(weakref.ref(t),t.untyped_storage().nbytes()) for t in (z,r)]
    p=s["report"];p["decoded_pairs"]+=1
    p["peak_live_decoded_bytes"]=max(p["peak_live_decoded_bytes"],sum(n for ref,n in s["refs"] if ref() is not None))
    p["peak_live_decoded_tensors"]=max(p["peak_live_decoded_tensors"],len(s["refs"]))

def authorize_lazy_if_scoped(loop,frame,z,r,row):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return False
    s["report"]["authorized_pairs"]+=1
    if s["report"]["mode"]=="eager":return False
    if frame.tick_id in s["authorized"] or row.get("lazy_authorized"):
        raise RuntimeError("Native physical lazy pair authorized twice")
    s["authorized"][frame.tick_id]=(id(z),id(r),row)
    row["lazy_authorized"]=True
    return True

def track_eager_if_scoped(loop,z,r):
    s=_SCOPE.get()
    if s is not None and s["loop"] is loop:
        if s["report"]["mode"]!="eager":raise RuntimeError("Unexpected eager physical decode")
        _track(s,z,r)

def is_authorized_lazy_pair(loop,frame,z,r):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop or s["report"]["mode"]!="lazy":return False
    token=s["authorized"].get(frame.tick_id)
    return token is not None and token[:2]==(id(z),id(r))

def decode_mesh_pair_if_scoped(mesh,z,r,tick_id):
    from .cam_eligibility_frames import EligibilityFrame,open_eligibility
    from ziwago.organism.trainer_handoff import data_sha256
    s=_SCOPE.get()
    if type(z) is not EligibilityFrame and type(r) is not EligibilityFrame:return z,r
    if (s is None or s["mesh"] is not mesh or s["report"]["mode"]!="lazy"
        or type(z) is not EligibilityFrame or type(r) is not EligibilityFrame or z.tick!=r.tick or z.tick!=tick_id):
        raise ValueError("Actual native authorized lazy physical pair required")
    token=s["authorized"].pop(tick_id,None)
    if token is None or token[:2]!=(id(z),id(r)):raise ValueError("Native authorized lazy pair identity mismatch")
    row=token[2];dz=open_eligibility(z);dr=open_eligibility(r)
    if row["consumed"] or data_sha256(dz)!=row["zonal_sha256"] or data_sha256(dr)!=row["recurrent_sha256"]:
        raise RuntimeError("Native exact lazy source reconstruction differs")
    row.update(consumed=True,decode_exact=True)
    _track(s,dz,dr)
    return dz,dr

def mesh_lazy_active(mesh):
    s=_SCOPE.get()
    return s is not None and s["mesh"] is mesh and s["report"]["mode"]=="lazy"
