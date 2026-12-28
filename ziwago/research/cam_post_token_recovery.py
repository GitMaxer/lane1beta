"""Explicit, revocable, single-path native post-token recovery budget.

No target, answer length or EOS request is accepted. An existing native
physical window can continue only after it finds no fresh winner. The
first distribution keeps its old cap; subsequent cap is bounded by the
actual emitted prefix and remaining total-call budget. Actual raw events
and token-onset clocks witness the accounting before results leave scope.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import torch

from .cam_scope_lease import scoped_state,require_live_scope
from ziwago.organism.trainer_handoff import data_sha256

_SCOPE=ContextVar("cam_post_token_recovery",default=None)

@dataclass(frozen=True)
class PostTokenRecoveryPolicy:
    post_cap:int=1
    total_cap:int=5
    def __post_init__(self):
        if (type(self.post_cap) is not int or self.post_cap not in (1,2,4)
                or type(self.total_cap) is not int or not 1<=self.total_cap<=5):
            raise ValueError("Exact bounded post-token recovery policy")

def next_cap(policy,base_cap,prefix,used):
    if (type(policy) is not PostTokenRecoveryPolicy or type(base_cap) is not int or base_cap!=1
            or type(prefix) is not list or any(type(i) is not int for i in prefix)
            or type(used) is not int or not 0<=used<=policy.total_cap):
        raise ValueError("Exact post-token budget inventory")
    return min(base_cap if not prefix else policy.post_cap,policy.total_cap-used)

@contextmanager
def post_token_recovery_trial(core,policy,*,disposable=False):
    if (type(policy) is not PostTokenRecoveryPolicy or disposable is not True or _SCOPE.get() is not None
            or not core._evaluation_depth or core.learning_enabled or core.life.training_active):
        raise ValueError("Exact disposable read-only post-token receiver required")
    rows=[]
    with scoped_state(_SCOPE,dict(core=core,policy=policy,rows=rows,started=False,sealed=False,
                                  pending=None,expected=[],terminal=False,query=None,used=0,extra_ticks=0)):
        yield rows

def begin_beam(core,q,*,base_cap,beam_width,branch_factor,max_tokens,initial_role_state_ids):
    s=require_live_scope(_SCOPE.get())
    if s is None:return None
    if (s["core"] is not core or s["started"] or s["sealed"] or initial_role_state_ids
            or beam_width!=1 or branch_factor!=1 or type(max_tokens) is not int or not 1<=max_tokens<=3
            or base_cap!=1 or not core._evaluation_depth or core.learning_enabled or core.life.training_active):
        raise RuntimeError("Post-token budget requires a single bounded non-chained native beam")
    s["started"]=True;s["query"]=data_sha256(q)
    return s

def request_window(core,s,q,position,prefix,surface,base_cap):
    if s is None:return base_cap
    if (require_live_scope(_SCOPE.get()) is not s or s["core"] is not core or s["sealed"] or s["terminal"]
            or s["pending"] is not None or not s["started"] or data_sha256(q)!=s["query"]
            or type(position) is not int or position!=len(prefix) or prefix!=s["expected"] or prefix!=surface
            or core.eos_token_id in prefix):
        raise RuntimeError("Post-token budget requires actual prior native surface prefix")
    cap=next_cap(s["policy"],base_cap,prefix,s["used"])
    theta=core.life.hippo.theta
    s["pending"]=dict(position=position,prefix=list(prefix),cap=cap,used_before=s["used"],
                      tick_before=int(core.chemistry.tick),theta_mode=theta.mode,theta_before=theta._token_index)
    return cap

def finish_window(core,s,tokens,logits,out):
    if s is None:return
    if require_live_scope(_SCOPE.get()) is not s or s["core"] is not core or s["pending"] is None:
        raise RuntimeError("Lost native post-token budget window")
    row=s["pending"];s["pending"]=None
    from .cam_delivery import capture_distribution_delivery,_window_counts
    event=core.spiking_language_loop.last_spike_nonzero
    if (type(event) is not bool or type(tokens) is not list or not tokens
            or not isinstance(logits,torch.Tensor) or logits.shape!=(len(tokens),)
            or not bool(torch.isfinite(logits).all())):
        raise RuntimeError("Post-token budget requires actual finite native distribution")
    frames=tuple(out.zone_event_frames);delivery=capture_distribution_delivery(core,frames,out,event)
    windows,ticks=_window_counts(delivery,row["cap"])
    after=int(core.chemistry.tick);theta=core.life.hippo.theta
    if ([f.tick_id for f in frames]!=list(range(row["tick_before"]+1,after+1)) or
            theta.mode!=row["theta_mode"] or (theta.mode=="token" and theta._token_index!=row["theta_before"]+1)):
        raise RuntimeError("Additional dwell changed actual native token onset or physical frame clock")
    s["used"]+=windows;s["extra_ticks"]+=ticks
    if s["used"]>s["policy"].total_cap:raise RuntimeError("Post-token recovery total budget exceeded")
    argmax=int(tokens[int(logits.argmax())])
    row.update(tick_after=after,theta_after=theta._token_index,extra_windows=windows,extra_ticks=ticks,
               used_after=s["used"],eventful=event,argmax=argmax,
               frame_sha256=[data_sha256([f.spikes_by_zone,f.mesh_winner_zones,f.mesh_final_source,f.mesh_activity]) for f in frames])
    s["rows"].append(row)
    if event:s["expected"]=row["prefix"]+[argmax]
    if not event or argmax==core.eos_token_id:s["terminal"]=True

def recovery_summary(core,base_cap,used,ticks):
    default=dict(enabled=base_cap>0,executed=used>0,extra_windows_per_silent_token_cap=int(base_cap),
                 extra_windows_used=used,extra_ticks_used=ticks)
    s=require_live_scope(_SCOPE.get())
    if s is None:return default
    if (s["core"] is not core or not s["started"] or s["sealed"] or s["pending"] is not None
            or not s["rows"] or s["used"]!=used or s["extra_ticks"]!=ticks or base_cap!=1):
        raise RuntimeError("Reported native recovery differs from bound post-token budget")
    s["sealed"]=True;p=s["policy"]
    return dict(default,extra_windows_per_silent_token_cap=max(base_cap,p.post_cap),policy="post_token_budgeted",
                first_position_cap=base_cap,post_token_cap=p.post_cap,total_extra_window_cap=p.total_cap)
