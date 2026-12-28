"""Experimental native CA3 sequence-only bridge across explicitly declared gaps.
Actual native writer and physical tick receipts, bounded local decayed trace.
Not inference of chronology; no modification to baseline resets.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar("cam_ca3_gap_bridge",default=None)

@dataclass(frozen=True)
class GapPolicy:
    mode:str="decay"
    tau:float=12.
    max_gap:int=32
    def __post_init__(self):
        if (self.mode not in ("none","fixed","decay","sham") or type(self.tau) not in (int,float)
            or not math.isfinite(self.tau) or not 1<=self.tau<=256 or type(self.max_gap) is not int or not 1<=self.max_gap<=256):
            raise ValueError("Bounded native gap trace policy")


def gap_owner_sha(owner):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([owner.w_ca3,owner.w_ca3_seq,owner.w_ca3_assoc,owner.n_stored,owner.tick_n,owner._prev_ca3_act])


@contextmanager
def gap_link_trial(owner,*,policy,schedule,source_sha256,anchor_sha256,disposable=False,capture=None):
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from .cam_sensory_anchor import _unstacked
    from .cam_gap_source_cue import GapSourceCapture,seal_gap_capture,_READ
    if (type(owner) is not Hippocampus or type(policy) is not GapPolicy or disposable is not True
        or _SCOPE.get() is not None or _READ.get() is not None or not _unstacked() or type(schedule) is not tuple
        or (capture is not None and (type(capture) is not GapSourceCapture or capture._entries is not None))
        or not 1<=len(schedule)<=256 or owner.w_ca3.device.type!="cpu" or owner.w_ca3.dtype!=torch.float32
        or owner.w_ca3.numel()>4_000_000 or owner._prev_ca3_act is not None
        or runtime_source_sha256()!=source_sha256 or gap_owner_sha(owner)!=anchor_sha256):
        raise ValueError("Exact bounded disposable CA3 gap owner required")
    seen={}
    for row in schedule:
        if (type(row) is not tuple or len(row)!=4 or type(row[0]) is not bool
            or type(row[3]) is not str or len(row[3])!=64):raise ValueError("Explicit bounded physical input plan")
        learn,trajectory,ordinal,_=row
        if learn:
            if type(trajectory) is not str or not trajectory or type(ordinal) is not int or ordinal!=seen.get(trajectory,-1)+1:
                raise ValueError("Explicit trajectory ordinal required")
            seen[trajectory]=ordinal
        elif trajectory is not None or ordinal is not None:raise ValueError("Gap is not a chronology event")
    if len(seen)>32 or (capture is not None and sum(x[0] for x in schedule)>64):raise ValueError("Bounded local trajectory traces")
    state=dict(owner=owner,policy=policy,schedule=schedule,start=owner.tick_n,rows=[],traces={},prior_round={},pending=None,
               start_seq_sha256=data_sha256(owner.w_ca3_seq),capture=capture,captured=[])
    token=_SCOPE.set(state)
    try:
        yield state["rows"]
        if state["pending"] is not None or len(state["rows"])!=len(schedule):
            raise RuntimeError("Incomplete actual native CA3 gap sequence")
        if capture is not None:seal_gap_capture(capture,owner,source_sha256,state["captured"],state["rows"])
    finally:_SCOPE.reset(token)


def gap_begin_if_scoped(owner,ec_in,learn):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_sensory_anchor import _unstacked
    if not _unstacked() or s["pending"] is not None or len(s["rows"])>=len(s["schedule"]) or owner.tick_n!=s["start"]+len(s["rows"]):
        raise RuntimeError("CA3 gap schedule position/time mismatch")
    expected=s["schedule"][len(s["rows"])]
    if learn!=expected[0] or data_sha256(ec_in.detach().flatten())!=expected[3]:
        raise ValueError("Actual native input differs from declared chronology")
    if learn and owner._prev_ca3_act is not None:
        raise ValueError("Gap bridge requires ordinary native reset, not stacked native adjacency")
    s["pending"]=dict(tick=owner.tick_n+1,before_count=owner.n_stored,
        before_seq_sha256=data_sha256(owner.w_ca3_seq),learn=learn,trajectory=expected[1],ordinal=expected[2],
        input_sha256=expected[3],source=None,scale=0.,sequence_write=False)
    if s["capture"] is not None and learn:
        s["pending_input"]=ec_in.detach().flatten().clone()
    return s


def gap_after_store_if_scoped(owner,s,ca3):
    if s is None:return
    from ziwago.organism.trainer_handoff import data_sha256
    p=s["pending"];policy=s["policy"]
    if not p["learn"] or owner.tick_n!=p["tick"] or owner.n_stored!=p["before_count"]+1 or owner._prev_ca3_act is None:
        raise RuntimeError("Actual informative native CA3 writer required")
    native=ca3.mean(0) if ca3.ndim==2 else ca3
    cur=(native>=native.mean()).float()
    if not torch.equal(cur,owner._prev_ca3_act) or data_sha256(owner.w_ca3_seq)!=p["before_seq_sha256"]:
        raise RuntimeError("Native reset/actual writer proof differs")
    trajectory=p["trajectory"];ordinal=p["ordinal"];previous=s["traces"].get(trajectory)
    if ordinal==0:
        if previous is not None:raise RuntimeError("Duplicate declared trajectory start")
    elif previous is None or previous["ordinal"]!=ordinal-1:
        raise RuntimeError("Missing witnessed actual predecessor")
    else:
        delta=p["tick"]-previous["tick"]
        p["actual_predecessor_tick"]=previous["tick"];p["actual_gap_ticks"]=delta
        if policy.mode!="none" and 1<=delta<=policy.max_gap:
            selected=previous
            if policy.mode=="sham":
                other=[]
                for k,v in sorted(s["traces"].items()):
                    if k==trajectory:continue
                    candidate=v if v["ordinal"]==ordinal-1 else s["prior_round"].get(k)
                    if candidate is not None and candidate["ordinal"]==ordinal-1:other.append(candidate)
                if not other:raise RuntimeError("Yoked wrong-context control has no observed alternative")
                selected=other[0]
            prev=selected["code"];gain=1. if policy.mode=="fixed" else math.exp(-delta/policy.tau)
            dw=(torch.outer(cur,prev)-.30*torch.outer(prev,cur))/max(1.,float(cur.sum()))
            dw.fill_diagonal_(0.)
            before=owner.w_ca3_seq.detach().clone()
            owner.w_ca3_seq=(.995*owner.w_ca3_seq+max(owner.cfg.eta_ca3*12.,.12)*gain*dw).clamp(-1.,1.)
            p.update(source=dict(trajectory=selected["trajectory"],ordinal=selected["ordinal"],tick=selected["tick"],
                code_sha256=selected["code_sha256"],input_sha256=selected["input_sha256"]),
                scale=gain,sequence_write=True,delta_norm=float((owner.w_ca3_seq-before).norm()))
    p.update(code_sha256=data_sha256(cur),actual_writer_code=cur.int().tolist())
    if s["capture"] is not None:
        raw=s.pop("pending_input")
        if raw.device.type!="cpu" or raw.dtype!=torch.float32 or not bool(raw.double().norm()>0):raise RuntimeError("Invalid native captured raw source")
        s["captured"].append(dict(trajectory=trajectory,ordinal=ordinal,tick=p["tick"],input_sha256=p["input_sha256"],code_sha256=p["code_sha256"],input=raw,code=cur.detach().clone()))
    if previous is not None:s["prior_round"][trajectory]=previous
    s["traces"][trajectory]=dict(trajectory=trajectory,ordinal=ordinal,tick=p["tick"],input_sha256=p["input_sha256"],
                                 code_sha256=p["code_sha256"],code=cur.detach().clone())


def gap_finish_if_scoped(owner,s):
    if s is None:return
    from ziwago.organism.trainer_handoff import data_sha256
    p=s["pending"]
    if owner.tick_n!=p["tick"] or owner.n_stored!=p["before_count"]+int(p["learn"]):
        raise RuntimeError("Native gap physical event counters differ")
    p["after_seq_sha256"]=data_sha256(owner.w_ca3_seq)
    if not p["sequence_write"] and p["after_seq_sha256"]!=p["before_seq_sha256"]:
        raise RuntimeError("Unwitnessed native sequence weight write")
    s["rows"].append(p);s["pending"]=None
