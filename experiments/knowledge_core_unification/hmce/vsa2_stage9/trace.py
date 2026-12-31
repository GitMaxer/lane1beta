"""Event-qualified transport across the next recurrent ticks.

A recent qualified source event may alter subsequent silent recurrence.
The latch is per trial and never writes an event, token or HKB assertion.
No knowledge identity, external answer or context-switch marker enters.
"""
from contextlib import contextmanager
from dataclasses import dataclass,field
import math
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ..vsa2_stage8.event_credit import innovation

@dataclass(frozen=True)
class Policy:
    drop:float=.30
    scale:float=.05
    decay:float=.65
    horizon:int=2
    fixed:float=1.
    def __post_init__(self):
        if not (all(type(x) in (int,float) and math.isfinite(x) for x in (self.drop,self.scale,self.decay,self.fixed)) and 0<=self.drop<=.35 and .005<=self.scale<=1 and 0<=self.decay<=1 and type(self.horizon) is int and 1<=self.horizon<=4 and 1-self.drop<=self.fixed<=1):
            raise ValueError("bounded phase transport")

@dataclass
class Trace:
    policy:Policy
    credit:float=field(default=0.,init=False)
    age:int=field(default=0,init=False)
    source_tick:int|None=field(default=None,init=False)
    last_tick:int|None=field(default=None,init=False)
    _pending:tuple|None=field(default=None,init=False,repr=False)
    def __post_init__(self):
        if type(self.policy) is not Policy:raise ValueError("exact transport policy")
    def clear(self):
        self.credit=0.;self.age=0;self.source_tick=None
    def before(self,tick,*,awake,has_input,has_prior,mode):
        if mode not in ('latched','fixed','stock'):raise ValueError("mode")
        if type(tick) is not int or tick<1 or any(type(v) is not bool for v in (awake,has_input,has_prior)):
            raise ValueError("exact physical tick and observation flags required")
        if self._pending is not None:raise ValueError("missing terminal receipt for previous tick")
        if self.last_tick is not None and tick!=self.last_tick+1:raise ValueError("nonconsecutive native receipt")
        self.last_tick=tick;self._pending=(tick,awake,has_input,has_prior)
        if not awake or not has_prior:
            self.clear()
            return 1.,None,False
        if has_input:
            # Qualification for the next window belongs to the actual winner
            # from this tick. Never carry old credit through a failed event.
            self.clear()
            return 1.,None,False
        if not self.credit or self.age>=self.policy.horizon:
            self.clear()
            return 1.,None,False
        eligible=self.source_tick
        gain=1.-self.policy.drop*self.credit*(self.policy.decay**self.age)
        self.age+=1
        return (gain if mode=='latched' else self.policy.fixed if mode=='fixed' else 1.),eligible,True
    def after(self,tick,*,awake,has_input,has_prior,novelty,actual_winner):
        if (type(tick) is not int or any(type(v) is not bool for v in (awake,has_input,has_prior,actual_winner))
                or self._pending!=(tick,awake,has_input,has_prior)):
            raise ValueError("duplicate or inconsistent terminal receipt")
        if type(novelty) not in (float,int) or not math.isfinite(novelty) or not 0<=novelty<=1:raise ValueError("novelty")
        self._pending=None
        if not awake:return
        if has_input:
            self.clear()
            if actual_winner and has_prior and novelty>0:
                self.credit=novelty/(novelty+self.policy.scale)
                self.age=0;self.source_tick=tick

@contextmanager
def transport(core,mode,policy=Policy()):
    """Temporary single-owner hook; original MESH decides actual sources."""
    owner=core.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate
    if getattr(original,'_hmce9_transport',False):raise RuntimeError("nested experimental transport")
    trace=Trace(policy);receipts=[]
    if any((core.learning_enabled,core.life.learning_enabled,core.online_learning_enabled,core.dialogue_writes_enabled)):raise RuntimeError("only disposable readonly native trial")
    if mode not in ('latched','fixed','stock'):raise ValueError("mode")
    def integrate(mesh,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kw):
        if mesh is not owner:return original(mesh,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kw)
        prior=mesh.population_state.detach()
        has_input=bool(spikes_by_zone.any());has_prior=bool(prior.any())
        awake=chemistry is not None and chemistry.phase=='awake'
        n,eligible_event=innovation(spikes_by_zone,zone_weights,prior,mesh) if has_input and has_prior else (0.,False)
        gain,source,eligible=trace.before(tick_id,awake=awake,has_input=has_input,has_prior=has_prior,mode=mode)
        base=mesh.base_retention
        try:
            mesh.base_retention=base*gain
            result=original(mesh,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kw)
        finally:mesh.base_retention=base
        winner=bool((result.final_source>=0).any())
        trace.after(tick_id,awake=awake,has_input=has_input,has_prior=has_prior,novelty=n,actual_winner=winner)
        receipts.append(dict(tick=tick_id,source_tick=source,eligible=eligible,has_input=has_input,has_prior=has_prior,awake=awake,qualified_event=trace.source_tick==tick_id,
                             novelty=n,gain=gain,actual_retention=float(result.recurrent_retention),actual_winner=winner,credit_after=trace.credit,age_after=trace.age))
        return result
    integrate._hmce9_transport=True
    try:
        CorticalSynapticMesh.integrate=integrate
        yield receipts
    finally:
        CorticalSynapticMesh.integrate=original
