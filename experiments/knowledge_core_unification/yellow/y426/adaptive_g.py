"""Detached reference: paired outcome plasticity for independent zone controller g.
No native observation adapter, memory write, cryptographic trust, or runtime hook.
"""
from dataclasses import dataclass, asdict
import hashlib
import hmac
import json
import numpy as np


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def pin_h(h):
    a = np.asarray(h)
    if a.ndim != 1 or a.dtype.kind != 'f' or not np.isfinite(a).all():
        raise ValueError('h must be a finite floating vector')
    return _digest((a.dtype.str, a.shape, a.tobytes().hex()))


def _bounded(x):
    return np.isfinite(x) and 0 <= x <= 1


@dataclass(frozen=True)
class Trial:
    owner: str
    source: str
    revision: str
    context: str
    pair: str
    snapshot: str
    stimulus: str
    start: int
    ticks: int
    atp: float
    ado: float
    h_pin: str

    def __post_init__(self):
        if not all(type(v) is str and v for v in (self.owner,self.source,self.revision,self.context,self.pair,self.snapshot,self.stimulus,self.h_pin)):
            raise ValueError('missing trial identifiers')
        if type(self.start) is not int or type(self.ticks) is not int or self.start < 0 or self.ticks <= 0 or not _bounded(self.atp) or not _bounded(self.ado):
            raise ValueError('invalid trial clock or physiology')


@dataclass(frozen=True)
class Plan:
    trial: Trial
    zones: tuple
    weights: tuple
    alternatives: tuple
    cost: float
    status: str
    g_generation: int
    feature: tuple
    mode: str
    eligible: tuple
    study_id: str
    state_pin: str
    @property
    def pin(self): return _digest(asdict(self))


@dataclass(frozen=True)
class Observation:
    plan_pin: str
    owner: str
    physical_event_id: str
    start: int
    end: int
    dose: float
    spikes: int
    zone_spikes: tuple
    atp_after: float
    ado_after: float
    utility: float
    source: str
    revision: str
    context: str
    evidence_pin: str
    attestation: str = ''


def sign_observation(o,key):
    """External observer helper; key must not be made available to untrusted callers."""
    from dataclasses import replace
    payload=asdict(o); payload.pop('attestation')
    return replace(o,attestation=hmac.new(key,_digest(payload).encode(),hashlib.sha256).hexdigest())


class Controller:
    """Owner-preregistered trial controller. Feedback only updates g after matched
    intervention/control observations. Observation HMAC verifies the supplied trusted observer key, not native provenance.
    The adapter must independently acquire physical events and protect the key.
    """
    def __init__(self, feature_dim, costs, *, study_id, observer_key, capacity=4096, lr=.2, decay=.75, bound=3., margin=.08):
        if type(study_id) is not str or not study_id or not isinstance(observer_key,bytes) or len(observer_key)<32 or type(capacity) is not int or capacity<8: raise ValueError('invalid study, observer key or capacity')
        self.study_id,self._observer_key,self.capacity=study_id,observer_key,capacity
        self._registered={}
        self.costs=np.asarray(costs,dtype=float).copy()
        if type(feature_dim) is not int or feature_dim<1 or self.costs.ndim!=1 or len(self.costs)<2 or not np.isfinite(self.costs).all() or np.any(self.costs<=0) or not np.isfinite(self.costs.sum()): raise ValueError('invalid costs/features')
        if not all(np.isfinite([lr,decay,bound,margin])) or not 0<lr<=1 or not 0<=decay<1 or bound<=0 or margin<0: raise ValueError('invalid controller constants')
        self.costs.flags.writeable=False
        self._W=np.zeros((len(self.costs),feature_dim+1+len(self.costs)))
        self.lr,self.decay,self.bound,self.margin=lr,decay,bound,margin
        self._history={}; self._last_end={}; self._plans={}; self._used=set(); self._pairs=set(); self._fork_snapshots={}; self._last_event={}; self.generation=0

    def register_pair(self,a,b):
        """Explicitly preregister independent disposable fit owners; no cross-study update."""
        if a.pair!=b.pair or a.owner==b.owner or a.pair in self._pairs or a.pair in self._registered or len(self._registered)>=self.capacity: raise ValueError('invalid pair registration')
        self._registered[a.pair]=(a,b)

    @property
    def state(self): return self._W.copy()

    def fork_history(self,parent,children,*,parent_event,clone_snapshot):
        """Copy only verified controller history into externally attested disposable clones.

        The native adapter must independently prove snapshot equality; this detached
        class checks exact declared snapshot/previous event and fresh owner identities.
        """
        if len(self._history)+len(children)>self.capacity: raise ValueError('history capacity exhausted')
        if self._last_event.get(parent)!=parent_event or not clone_snapshot or not isinstance(children,tuple) or len(children)<2 or len(set(children))!=len(children) or any(type(c) is not str or not c or c==parent or c in self._history for c in children): raise ValueError('invalid history fork')
        for c in children:
            self._history[c]=self._history[parent].copy()
            self._last_end[c]=self._last_end[parent]
            self._fork_snapshots[c]=clone_snapshot

    def _feature(self,h,owner):
        x=np.asarray(h,dtype=float)
        n=np.linalg.norm(x)
        if not np.isfinite(n) or n==0 or len(x)+1+len(self.costs)!=self._W.shape[1]: raise ValueError('invalid feature')
        history=self._history.get(owner,np.zeros(len(self.costs)))
        f=np.r_[x/n,1.,history]
        return f/np.linalg.norm(f)

    def plan(self,h,trial,*,eligible=None,k=1,budget=np.inf,mode='adaptive',forced=None):
        if pin_h(h)!=trial.h_pin: raise ValueError('h pin mismatch')
        if not np.isfinite(budget) and budget!=np.inf or budget<=0 or type(k) is not int or k<1: raise ValueError('invalid budget')
        if mode not in {'adaptive','frozen','fixed','chemical_frozen','sham'}: raise ValueError('invalid mode')
        if trial.start<self._last_end.get(trial.owner,-1): raise ValueError('stale trial')
        if trial.owner in self._fork_snapshots and trial.snapshot!=self._fork_snapshots[trial.owner]: raise ValueError('fork snapshot mismatch')
        if eligible is None: eligible=tuple(range(len(self.costs)))
        if not isinstance(eligible,tuple) or len(set(eligible))!=len(eligible) or any(type(i) is not int or not 0<=i<len(self.costs) for i in eligible): raise ValueError('invalid eligibility')
        f=self._feature(h,trial.owner)
        raw=self._W@f
        if mode=='frozen': raw=np.zeros_like(raw)
        if mode=='sham': raw=np.roll(raw,1)
        atp,ado=(1.,0.) if mode=='chemical_frozen' else (trial.atp,trial.ado)
        deficit=max(0.,1.-atp+ado)
        score=raw-.15*deficit*self.costs
        ranked=tuple(sorted(eligible,key=lambda j:(-score[j],j)))
        chosen=[]; cost=0.
        for j in ranked:
            if cost+self.costs[j]<=budget and len(chosen)<k:
                chosen.append(j); cost+=self.costs[j]
        # Forced matched intervention is a distinct calibration mode, never autonomous acceptance.
        if forced is not None:
            if not isinstance(forced,tuple) or len(set(forced))!=len(forced) or not 0<len(forced)<=k or any(type(j) is not int or j not in eligible for j in forced) or sum(self.costs[j] for j in forced)>budget: raise ValueError('invalid forced intervention')
            chosen=list(forced); cost=float(sum(self.costs[j] for j in forced)); status='intervention'
        elif not chosen:
            status='budget_refusal'
        elif len(chosen)<k:
            status='budget_refusal'
        elif any(score[chosen[-1]]-score[j]<self.margin for j in ranked if j not in chosen and self.costs[j]+cost-self.costs[chosen[-1]]<=budget):
            status='ambiguous'
        else: status='selected'
        alt=tuple(j for j in ranked if j not in chosen)
        if status in ('budget_refusal','ambiguous'):
            alt=tuple(chosen)+alt; chosen=[]; cost=0.
        z=score[chosen]; w=np.exp((z-z.max())*2*np.clip(atp/(1+ado),.30,1.30)) if chosen else np.array([])
        if chosen: w/=w.sum()
        p=Plan(trial,tuple(chosen),tuple(float(v) for v in w),alt,float(cost),status,self.generation,tuple(float(v) for v in f),mode,eligible,self.study_id,_digest(self._W.tobytes().hex()))
        if p.pin not in self._plans and len(self._plans)>=self.capacity: raise ValueError('plan capacity exhausted')
        self._plans[p.pin]=p
        if pin_h(h)!=trial.h_pin: raise RuntimeError('h mutated')
        return p

    def _verify(self,p,o,observations):
        t=p.trial
        if p.study_id!=self.study_id or p.state_pin!=_digest(self._W.tobytes().hex()) or self._plans.get(p.pin)!=p or p.g_generation!=self.generation or p.status not in ('selected','intervention') or not p.zones: raise ValueError('unissued/stale/refused plan')
        identity=(o.owner,o.physical_event_id)
        if not hmac.compare_digest(sign_observation(o,self._observer_key).attestation,o.attestation): raise ValueError('observer authentication failed')
        if not o.physical_event_id or not o.evidence_pin or observations.get(identity)!=o or identity in self._used: raise ValueError('unattested or reused physical event')
        if (o.plan_pin,o.owner,o.source,o.revision,o.context,o.start,o.end)!=(p.pin,t.owner,t.source,t.revision,t.context,t.start,t.start+t.ticks): raise ValueError('mismatched event provenance')
        if t.start<self._last_end.get(t.owner,-1) or type(o.spikes) is not int or o.spikes<=0 or not np.isfinite(o.dose) or o.dose<=0 or not _bounded(o.utility) or not _bounded(o.atp_after) or not _bounded(o.ado_after): raise ValueError('missing physical response or invalid event')
        if not isinstance(o.zone_spikes,tuple) or len(o.zone_spikes)!=len(self.costs) or any(type(v) is not int or v<0 for v in o.zone_spikes) or sum(o.zone_spikes)!=o.spikes or not any(o.zone_spikes[j]>0 for j in p.zones): raise ValueError('missing selected-zone activity or inconsistent spike counts')
        return identity

    def update_pair(self,a,oa,b,ob,observations):
        ia=self._verify(a,oa,observations); ib=self._verify(b,ob,observations)
        ta,tb=a.trial,b.trial
        if self._registered.get(ta.pair)!=(ta,tb): raise ValueError('unregistered fit owners')
        if len(self._used)+2>self.capacity or len(self._history|{ta.owner:None,tb.owner:None})>self.capacity: raise ValueError('event/history capacity exhausted')
        if a.mode!='adaptive' or b.mode!='sham' or ia==ib or ta.owner==tb.owner or ta.pair in self._pairs or a.zones==b.zones: raise ValueError('not an independent paired adaptive/sham intervention')
        if (ta.source,ta.revision,ta.context,ta.pair,ta.snapshot,ta.stimulus,ta.start,ta.ticks,ta.atp,ta.ado,ta.h_pin,a.eligible,a.cost,len(a.zones),a.feature)!=(tb.source,tb.revision,tb.context,tb.pair,tb.snapshot,tb.stimulus,tb.start,tb.ticks,tb.atp,tb.ado,tb.h_pin,b.eligible,b.cost,len(b.zones),b.feature) or oa.dose!=ob.dose: raise ValueError('unmatched source, state, time, route cost or dose')
        # Both routes share input/observed history; action contrast excludes common zones.
        delta=np.zeros(len(self.costs)); delta[list(a.zones)]+=1/len(a.zones);delta[list(b.zones)]-=1/len(b.zones)
        reward=oa.utility-ob.utility
        W=np.clip(self._W+self.lr*reward*np.outer(delta,np.asarray(a.feature)),-self.bound,self.bound)
        # Matched post-event histories are NOT used for future pairs unless equal again;
        # physical response may diverge, then caller must use a new matched snapshot.
        for p,o in ((a,oa),(b,ob)):
            old=self._history.get(p.trial.owner,np.zeros(len(self.costs))); evidence=np.asarray(o.zone_spikes,dtype=float)/o.spikes
            self._history[p.trial.owner]=self.decay*old+(1-self.decay)*evidence
            self._last_end[p.trial.owner]=o.end
            self._last_event[p.trial.owner]=(o.owner,o.physical_event_id)
            self._fork_snapshots.pop(p.trial.owner,None)
        self._W=W; self.generation+=1;self._used.update((ia,ib));self._pairs.add(ta.pair); self._registered.pop(ta.pair); self._plans.clear(); self._registered.clear()
        return reward
