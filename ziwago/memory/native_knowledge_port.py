"""First-class opt-in post-CA3 afferent port for Flat/MoE.

A session is explicit, synchronous and bound to one owner; ContextVar keeps
transport out of speculative/checkpoint state. No learned token score enters
the path. Existing CA3, router, dendrites, STDP, Mesh and decoder remain owners
of their own computation. Each active cortical zone consumes at most ONE
separate 64D lane per actual tick. No extra tick, forced route or 64D global
pooling in the C arms. Flat/B collapse is an explicit negative control.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import threading
from hashlib import sha256

import numpy as np

from .native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,frozen,unit,digest,number

_SESSION=ContextVar("native_knowledge_session",default=None)
_WINDOW=ContextVar("native_knowledge_window",default=None)
_LOCK=threading.RLock()
_OWNERS=set()
_CORES=set()
MODES=("observe","flat","B","C","CB")


def _hash_tensor(t):
    return digest(t.detach().float().cpu().contiguous().numpy())


@dataclass(frozen=True,eq=False)
class Lane:
    record: str
    kind: str
    index: int
    values: np.ndarray
    weight: float

    def __post_init__(self):
        object.__setattr__(self,"values",frozen(self.values,(64,)))
        number(self.weight)


def lanes(layout,payload,record,weight):
    """Fixed-width physical carriers; independent role/pair addresses retained."""
    result=[]
    for i,(name,s) in enumerate(zip(layout.names,layout.slices)):
        v=payload[s]
        for j in range(0,len(v),64):
            p=np.zeros(64,dtype=np.float32)
            part=v[j:j+64]; offset=s.start if i<3 else 0
            p[offset:offset+len(part)]=part
            if np.linalg.norm(p)>1e-12:
                # Carry page geometry unchanged; scale only at local afferent.
                result.append(Lane(record,name,j//64,p,weight))
    return tuple(result)


def collapse(items):
    """Same lane inventory/cost but destroy role identity before delivery."""
    if not items:return ()
    mean=np.mean([x.values for x in items],axis=0,dtype=np.float64).astype(np.float32)
    return tuple(Lane(x.record,"collapsed",x.index,mean,x.weight) for x in items)


class Session:
    def __init__(self,owner,core,source,mode,budget,max_gain):
        if not isinstance(core,NativeKnowledgeCore) or not isinstance(source,HarmonicCode) or source.layout!=core.layout:
            raise ValueError("compatible typed source and core required")
        if mode not in MODES or type(budget) is not int or not 1<=budget<=core.zones:
            raise ValueError("mode/budget")
        if owner.moe_cortex.n_columns!=core.zones:raise ValueError("zone topology mismatch")
        if _SESSION.get() is not None:raise RuntimeError("nested knowledge session")
        self.owner=owner;self.core=core;self.source=source
        self.mode=mode;self.budget=budget;self.max_gain=number(max_gain,0,.20)
        self.windows=[];self.events=[];self._closed=False;self.core_revision=core.revision
        self.ambiguous=False
        self.core_before=core.fingerprint()

    def learn_observed(self,key,*,protected=False,reward=1.,role=None,expected_revision=None):
        """One explicit, event-bound local commit AFTER successful native lesson.

        No write on free inference. Readout plasticity stays native. Select the
        latest actual event from a window whose activation is still current.
        At most one durable HKB or ZAP update per session.
        """
        if self._closed is False:raise RuntimeError("finish native request before learning")
        if self.core.revision!=self.core_revision:return "stale"
        if self.ambiguous:return "nonlinear_request"
        eligible=[(a,e) for a,e in self.events if e.spikes and e.mesh_tags and e.local_delivery and e.energy>=self.core.min_energy and e.zone in a.zones]
        if not eligible:return "no_local_event"
        existing=next((p for p in self.core.pages if p.key==key),None)
        if existing is None or role is not None:
            eligible=[(a,e) for a,e in eligible if e.read_record in ("source",self.source.fingerprint,"observed_source")]
            if not eligible:return "no_source_delivery"
        if existing is not None and role is not None:
            eligible=[(a,e) for a,e in eligible if e.zone==existing.zone]
            if not eligible:return "no_local_revision_event"
        a,e=max(eligible,key=lambda v:(v[1].tick,v[1].mesh_tags,-v[1].zone))
        if existing is None or role is not None:
            ok=self.core.acquire(key,self.source,a,e,protected=protected,role=role,expected_revision=expected_revision,reward=reward)
            return "acquired" if ok and existing is None else "revised" if ok else "refused"
        return "learned_zap" if self.core.learn(a,e,reward=reward) else "refused"


@contextmanager
def knowledge_session(owner,core,source,*,mode="CB",budget=2,max_gain=.1):
    """Explicit native owner API. Source is a typed sensory observation, not a teacher answer.

    Caller owns the native request and may retain the HKB's data-only state;
    free requests and speculative branches do not write HKB. Only a completed
    external lesson can call Session.learn_observed; caller must verify that
    alias/role provenance is valid and native training actually committed.
    """
    s=Session(owner,core,source,mode,budget,max_gain)
    with _LOCK:
        k=id(owner); c=id(core)
        if k in _OWNERS or c in _CORES:raise RuntimeError("owner or HKB already has a knowledge session")
        _OWNERS.add(k);_CORES.add(c)
    token=_SESSION.set(s)
    try:
        yield s
    except BaseException:
        s.events.clear()
        raise
    finally:
        _SESSION.reset(token);s._closed=True
        with _LOCK:
            _OWNERS.remove(k);_CORES.remove(c)


class Window:
    def __init__(self,s,q,position):
        self.session=s;self.cortex=s.owner.moe_cortex;self.start=int(s.owner.chemistry.tick)
        self.position=int(position);self.delivered=[]
        self.ca3=_hash_tensor(q);self.frame_rows=[]
        chem=s.owner.chemistry
        e=np.clip((chem.zone_atp*(1-chem.zone_ado)).detach().cpu().numpy(),0,1)
        rec=[]
        for z in range(s.core.zones):
            v=getattr(self.cortex,"_last_col_spikes",{}).get(z)
            rec.append(float((v!=0).float().mean()) if v is not None and v.numel() else 0.)
        state=chem.s
        c=tuple(float(np.clip(getattr(state,k,0.)/2.,0,1)) for k in ("ach","ne","da","ht"))
        self.plan=s.core.plan(s.source,e,rec,c,s.budget,adaptive=s.mode in ("B","CB","observe"))
        if self.plan.zones:
            p,calls=s.core.compose(s.source)
            resonances=s.core._recall_composed(s.source,self.plan,p,(0,1,2),2,.2)
        else:
            p=None;calls=0;resonances=()
        self.calls=calls
        self.by_zone={}
        for z,w in zip(self.plan.zones,self.plan.weights):
            # Keep HKB hypotheses distinct. Source fallback is explicit.
            candidates=[r for r in resonances if r.page.zone==z]
            group=tuple(l for r in candidates for l in lanes(s.core.layout,r.page.payload,r.page.key,min(1.,w*max(0.,r.score))))
            if not any(r.page.code.fingerprint==s.source.fingerprint for r in candidates):
                group=lanes(s.core.layout,p,"source",w)+group
            self.by_zone[z]=collapse(group) if s.mode in ("flat","B") else group
        self.readout=[dict(record=r.page.key,zone=r.page.zone,fields=list(r.fields),relations=list(r.interactions),score=r.score,weight=r.weight) for r in resonances]

    def afferent(self,z,x,tick):
        if z not in self.by_zone or not self.by_zone[z]:return x
        if x.ndim!=2 or tuple(x.shape)!=(1,64):raise ValueError("knowledge port requires one native 64D afferent")
        if tick<=self.start:raise ValueError("port clock not advancing")
        import torch
        group=self.by_zone[z]
        l=group[(tick-self.start-1+5*self.position+3*z)%len(group)]
        amp=0.
        base_norm=float(x.detach().float().norm())
        v= l.values
        chem=self.session.owner.chemistry
        current_energy=float(np.clip(float(chem.zone_atp[z])*(1-float(chem.zone_ado[z])),0,1))
        if (self.session.mode!="observe" and str(chem.phase)=="awake" and
                current_energy>=self.session.core.min_energy and np.linalg.norm(v)>1e-12 and base_norm>1e-12):
            # At most 20% of actual local afferent norm; no injection on zero.
            cap=min(self.session.max_gain,self.session.core.gain(z))*min(current_energy,self.plan.energy[z])*l.weight
            d=torch.as_tensor(np.array(unit(v),copy=True),device=x.device,dtype=x.dtype).reshape_as(x)
            amp=base_norm*cap
            y=x+d*amp
        else:y=x
        self.delivered.append(dict(tick=int(tick),zone=int(z),record=l.record,kind=l.kind,tile=l.index,
                                   geometry=digest(v),base=_hash_tensor(x),afferent=_hash_tensor(y),dose=amp,lane_count=len(group),
                                   base_norm=base_norm,energy=current_energy))
        return y

    def finish(self,out):
        s=self.session
        frames=tuple(out.zone_event_frames)
        seen={(r["tick"],r["zone"]):r for r in self.delivered}
        for f in frames:
            if f.mesh_final_source is None:continue
            counts=(f.spikes_by_zone!=0).sum(dim=(1,2))
            tags=f.mesh_final_source
            self.frame_rows.append(dict(tick=int(f.tick_id),spikes=_hash_tensor(f.spikes_by_zone),
                                        mesh=_hash_tensor(f.mesh_activity),final_source=_hash_tensor(tags),
                                        active=list(map(int,f.active_zone_ids))))
            for z in f.active_zone_ids:
                z=int(z); r=seen.get((int(f.tick_id),z))
                if r is None:continue
                n=int(counts[z]);m=int((tags==z).sum())
                # A nonzero port input was actually used, or this is an
                # explicit source-observation-only lesson with stock physics.
                local=bool(r["dose"]>0 or s.mode=="observe")
                if f.chemistry is None or f.chemistry.tick_id!=f.tick_id or str(f.chemistry.phase)!="awake":
                    continue
                a,b=(float(v) for v in f.chemistry.zone_state[z,:2])
                energy=float(np.clip(a*(1-b),0,1))
                e=Event(s.source.fingerprint,int(f.tick_id),z,n,m,energy,local,
                        "observed_source" if s.mode=="observe" else r["record"])
                s.events.append((self.plan,e))
        if s.windows and (self.position!=s.windows[-1]["position"]+1 or self.start<s.windows[-1]["start"]+s.windows[-1]["ticks"]):
            s.ambiguous=True
        s.windows.append(dict(position=self.position,ca3=self.ca3,start=self.start,
                              ticks=len(frames),active=list(self.plan.zones),weights=list(self.plan.weights),
                              energy=list(self.plan.energy),operator_calls=self.calls,
                              resonances=self.readout,deliveries=self.delivered,frames=self.frame_rows))


@contextmanager
def knowledge_window(owner,q,position):
    s=_SESSION.get()
    if s is None or s.owner is not owner:
        yield None;return
    if s.core.revision!=s.core_revision:raise RuntimeError("knowledge changed during request")
    if _WINDOW.get() is not None:raise RuntimeError("overlapping physical knowledge window")
    win=Window(s,q,position);t=_WINDOW.set(win)
    try:yield win
    finally:_WINDOW.reset(t)


def local_afferent(cortex,z,x,tick):
    w=_WINDOW.get()
    return x if w is None or w.cortex is not cortex else w.afferent(z,x,tick)
