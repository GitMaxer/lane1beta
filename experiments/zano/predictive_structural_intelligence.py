"""Wave51 pure structural prediction primitives. The reachability certificate
is a conservative zero-effect proof for the pinned native nonnegative mesh,
not a statistical prediction. Forecasts rank proposals only; native paired
intervention remains the acceptance authority. No task IDs or held-out labels.
"""
from collections import OrderedDict,Counter
from dataclasses import dataclass
import math
import numpy as np
from recurrent_neurogenesis import RowEdit,GrowthPolicy,_graph


@dataclass(frozen=True)
class PredictivePolicy:
    beam: int=8
    archive_keys: int=16
    archive_min_utility: float=.02
    retention_harm: float=.012
    calibration_rate: float=.25
    ratio_min: float=.25
    ratio_max: float=4.

    def __post_init__(self):
        if (type(self.beam) is not int or not 1<=self.beam<=32
                or type(self.archive_keys) is not int or not 1<=self.archive_keys<=64
                or not all(type(v) in (float,int) and math.isfinite(v) for v in
                    (self.archive_min_utility,self.retention_harm,self.calibration_rate,self.ratio_min,self.ratio_max))
                or not 0<=self.archive_min_utility<=2 or not 0<=self.retention_harm<=1
                or not 0<self.calibration_rate<=1 or not 0<self.ratio_min<=1<=self.ratio_max<=16):
            raise ValueError("predictive policy domain")


@dataclass(frozen=True)
class ConeCertificate:
    episode_id: int
    no_credit_influence: bool
    final_possible_difference: tuple
    final_credit_support: tuple
    ticks: int


class CausalCone:
    """Static union of OLD and proposed nonzero contacts. Inductive proof:
    both independent episodes reset to zero; support can only expand via
    identity, nonzero recurrent edges and actually presented zonal sources.
    Until a changed row is reachable, no difference can originate there.
    Thereafter differences can propagate via the union graph and identity.
    Nonnegative native max/clamp does not create dependence outside this cone.
    All targets of edited rows included, even unchanged slots (FP32 sum order).
    No reliance on amplitudes, approximate equality, or learned prediction.
    Only qualified for the pinned mesh, CPU B1, finite nonnegative inputs,
    no other structural/chemical/input difference between arms.
    """
    def __init__(self,targets,weights,generations,zone_targets,zone_weights,edit):
        _graph(targets,weights,generations)
        if (type(edit) is not RowEdit or not isinstance(zone_targets,np.ndarray)
                or zone_targets.dtype!=np.int64 or zone_targets.ndim!=3
                or zone_targets.shape[1:]!=targets.shape
                or not isinstance(zone_weights,np.ndarray) or zone_weights.dtype!=np.float32
                or zone_weights.shape!=zone_targets.shape or not np.isfinite(zone_weights).all()
                or np.any(zone_weights<0) or np.any(zone_targets<0) or np.any(zone_targets>=len(targets))):
            raise ValueError("causal cone domain")
        self.n=len(targets);self.z=zone_targets.shape[0];self.source=edit.nomination.source
        self.adj=[set(map(int,targets[i,weights[i]>0])) for i in range(self.n)]
        if (tuple(map(int,targets[self.source]))!=edit.before_targets
                or tuple(map(float,weights[self.source]))!=edit.before_weights
                or tuple(map(int,generations[self.source]))!=edit.before_generations):
            raise ValueError("stale cone")
        self.adj[self.source].update(t for t,w in zip(edit.after_targets,edit.after_weights) if w>0)
        self.zadj=[[set(map(int,zone_targets[z,i,zone_weights[z,i]>0]))
                     for i in range(self.n)] for z in range(self.z)]

    def _expand(self,values):
        out=set(values)
        for i in values:out.update(self.adj[i])
        return out

    def classify(self,episode_id,pulses,credit):
        if (type(episode_id) is not int or not 2<=len(pulses)<=16
                or len(credit)!=self.n or any(not math.isfinite(float(x)) for x in credit)):
            raise ValueError("cone episode")
        reach=set();delta=set()
        for tick in pulses:
            after=self._expand(delta)
            if self.source in reach:after.update(self.adj[self.source])
            external=set()
            for z,s,a in tick:
                if (type(z) is not int or type(s) is not int or not 0<=z<self.z
                        or not 0<=s<self.n or not math.isfinite(float(a)) or not 0<=a<=2):
                    raise ValueError("cone pulse")
                if a>0:external.update(self.zadj[z][s])
            reach=self._expand(reach)|external
            delta=after
            assert delta<=reach
        keys={i for i,x in enumerate(credit) if x!=0}
        return ConeCertificate(episode_id,not bool(delta&keys),tuple(sorted(delta)),tuple(sorted(keys)),len(pulses))


@dataclass(frozen=True)
class Forecast:
    source: int
    target: int
    slot: int
    kind: str
    raw_gain: float
    calibrated_gain: float
    predicted_ticks: int
    certified_zero: int
    priority: float
    calibration: float


class ValuePredictor:
    """First-hop signed-credit estimate from actual pre-reward source activity
    and proposed row weight change. Ignores nonlinear later collisions, so
    intentionally NOT a bound or authorization. Calibrated by only complete
    matched subsequent intervention results; two bounded kind-specific scalars.
    """
    def __init__(self,policy=PredictivePolicy()):
        self.policy=policy;self.scale={"birth":1.,"replace":1.};self.samples=Counter()

    def forecast(self,edit,cone,observations):
        if not observations:raise ValueError("empty forecast")
        s=edit.nomination.source
        vals=[];cost=zero=0
        # Row distribution change, not isolated single-contact delta.
        for e,pre in observations:
            cert=cone.classify(e.episode_id,e.pulses,e.credit)
            if cert.no_credit_influence:
                vals.append(0.);zero+=1;continue
            before=math.fsum(w*e.credit[t] for t,w in zip(edit.before_targets,edit.before_weights))
            after=math.fsum(w*e.credit[t] for t,w in zip(edit.after_targets,edit.after_weights))
            vals.append(.15*float(pre[s])*(after-before));cost+=2*cert.ticks
        raw=math.fsum(vals)/len(vals)
        factor=self.scale[edit.nomination.kind];cal=raw*factor
        return Forecast(s,edit.nomination.target,edit.nomination.slot,edit.nomination.kind,
                        raw,cal,cost,zero,max(0.,cal)/(1.+cost/len(vals)),factor)

    def settle(self,forecast,actual_mean):
        if type(forecast) is not Forecast or not math.isfinite(actual_mean):raise ValueError("forecast settlement")
        # No attempted estimate of unobserved later samples; caller must
        # supply full exact verdict (certified zero counts as exact).
        if forecast.raw_gain<=1e-8:return
        p=self.policy;ratio=max(p.ratio_min,min(p.ratio_max,actual_mean/forecast.raw_gain))
        self.scale[forecast.kind]=(1-p.calibration_rate)*self.scale[forecast.kind]+p.calibration_rate*ratio
        self.samples[forecast.kind]+=1


def sensory_key(episode):
    """First presented nonempty pulse support, no amplitude, no outcome label.
    This is a deliberately limited observable cue fingerprint; NOT a general
    recurrent context classifier. Simultaneous multi-source cues are distinct.
    """
    for tick in episode.pulses:
        key=tuple(sorted((z,s) for z,s,a in tick if a>0))
        if key:return key
    return ()


@dataclass(frozen=True)
class MemoryEntry:
    episode: object
    utility: float


class RetentionArchive:
    """One bounded past delivered episode per observable cue. Only store
    episodes with positive actual native utility. The current validation
    window supersedes a matching sensory key: do not demand contradictory
    outcomes from physically indistinguishable cue signatures. For disjoint
    keys, test old examples against the *current* graph before accepting edit.
    """
    def __init__(self,policy=PredictivePolicy()):
        self.policy=policy;self.entries=OrderedDict();self.last_id=-1
        self.evictions=0

    def observe(self,e,utility):
        if type(e.episode_id) is not int or e.episode_id<=self.last_id or not math.isfinite(utility):
            raise ValueError("archive order")
        self.last_id=e.episode_id
        key=sensory_key(e)
        if not key or utility<self.policy.archive_min_utility:return
        self.entries[key]=MemoryEntry(e,float(utility));self.entries.move_to_end(key)
        while len(self.entries)>self.policy.archive_keys:
            self.entries.popitem(last=False);self.evictions+=1

    def select(self,cutoff,validation):
        keys={sensory_key(e) for e in validation}
        candidates=[(k,v) for k,v in self.entries.items() if v.episode.episode_id<=cutoff]
        selected=[v for k,v in candidates if k not in keys]
        return tuple(sorted(selected,key=lambda x:x.episode.episode_id)),len(candidates)-len(selected)


def retention_veto(off,on,policy=PredictivePolicy()):
    if len(off)!=len(on) or any(not math.isfinite(x) for x in (*off,*on)):
        raise ValueError("retention pair")
    return any(a>=policy.archive_min_utility and b-a < -policy.retention_harm for a,b in zip(off,on))
