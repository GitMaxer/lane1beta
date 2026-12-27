"""Wave 33: immutable, budget-matched contact repair with paired interventions.

A shadow planner, not a native topology owner or learner. Each candidate
changes one existing recurrent destination, preserving all conductances.
Source ON/OFF trials, replay provenance and recorded objectives are caller
owned. A traffic proxy is not metabolic ATP.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Genome:
    targets: tuple
    weights: tuple
    generations: tuple
    protected: tuple

    def __post_init__(self):
        # Freeze even if callers supplied mutable rows.
        for name in ("targets","weights","generations","protected"):
            object.__setattr__(self,name,tuple(tuple(row) for row in getattr(self,name)))
        n=len(self.targets)
        if not n or any(len(getattr(self,k))!=n for k in ("weights","generations","protected")):
            raise ValueError("contact geometry")
        k=len(self.targets[0])
        if not k or any(len(row)!=k for group in (self.targets,self.weights,self.generations,self.protected) for row in group):
            raise ValueError("contact slots")
        for t,w,g,p in zip(self.targets,self.weights,self.generations,self.protected):
            if any(type(j) is not int or not 0<=j<n for j in t):
                raise ValueError("target index")
            if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in w):
                raise ValueError("conductance")
            if any(type(v) is not int or v<0 for v in g) or any(type(v) is not bool for v in p):
                raise ValueError("contact identity/protection")
            total=math.fsum(w)
            if total!=0 and abs(total-1)>1e-6:
                raise ValueError("row normalization")

    def identity(self, source, slot):
        if (type(source) is not int or type(slot) is not int or
                not 0<=source<len(self.targets) or not 0<=slot<len(self.targets[0])):
            raise ValueError("slot address")
        return (source,slot,self.generations[source][slot])

    def swap(self, source, slot, target):
        self.identity(source,slot)
        if type(target) is not int or not 0<=target<len(self.targets):
            raise ValueError("candidate destination")
        if self.protected[source][slot] or self.weights[source][slot]==0:
            raise ValueError("protected or inactive slot")
        if target==self.targets[source][slot] or any(j==target and w>0 for j,w in zip(self.targets[source],self.weights[source])):
            raise ValueError("unchanged or duplicate active destination")
        targets=[list(r) for r in self.targets]
        generations=[list(r) for r in self.generations]
        targets[source][slot]=target
        generations[source][slot]+=1
        return Genome(targets,self.weights,generations,self.protected)


@dataclass(frozen=True)
class PairedResponse:
    episode_ids: tuple
    on: tuple  # [episode, flattened time/population response]
    off: tuple
    traffic: tuple  # one nonnegative proxy value per episode, ON+OFF


@dataclass(frozen=True)
class Score:
    destination: int
    effect_loss: float
    sham_loss: float
    traffic: float


@dataclass(frozen=True)
class RepairReceipt:
    accepted: bool
    reason: str
    candidate: int | None
    proposal: Genome | None
    retired_identity: tuple | None
    new_identity: tuple | None
    train_baseline: Score | None
    train_scores: tuple
    validation_baseline: Score | None
    validation_candidate: Score | None


def _response(r,ids,width=None):
    if not isinstance(r,PairedResponse) or tuple(r.episode_ids)!=ids:
        raise ValueError("episode provenance mismatch")
    def real(v):
        a=np.asarray(v)
        if a.dtype.kind not in "iuf":
            raise ValueError("real response required")
        a=a.astype(np.float64,copy=True)
        if not np.isfinite(a).all() or np.any(np.abs(a)>1e6):
            raise ValueError("response admission")
        return a
    on,off,cost=map(real,(r.on,r.off,r.traffic))
    if (on.ndim!=2 or on.shape[0]!=len(ids) or on.shape[1]==0 or off.shape!=on.shape
            or cost.shape!=(len(ids),) or np.any(cost<0) or (width is not None and on.shape[1]!=width)):
        raise ValueError("response geometry")
    return on,off,cost


def plan_repair(genome, source, slot, destinations, train_ids, validation_ids,
                reference_train, reference_validation, evaluate, *, enabled=False,
                min_gain=.1, min_margin=.05, sham_tolerance=1e-10,
                max_traffic_ratio=1.10):
    """Choose one train winner and permit validation only to veto it.

    evaluate(genome, episode_ids) must replay matched source ON/OFF and
    return PairedResponse. Use deterministic frozen before-images, same
    independent exogenous input in both arms, and predeclared references.
    No source proof from observational correlation. The caller must enforce
    authentic owner/episode provenance beyond the exact supplied IDs.
    """
    if (not isinstance(genome,Genome) or type(enabled) is not bool
            or not math.isfinite(min_gain) or not 0<min_gain<=1
            or not math.isfinite(min_margin) or not 0<=min_margin<=1
            or not math.isfinite(sham_tolerance) or sham_tolerance<0
            or not math.isfinite(max_traffic_ratio) or not 1<=max_traffic_ratio<=2):
        raise ValueError("repair configuration")
    old=genome.identity(source,slot)
    def receipt(reason, candidate=None, base=None,scores=(),vb=None,vc=None,proposal=None):
        return RepairReceipt(proposal is not None,reason,candidate,proposal,
                old if proposal else None,proposal.identity(source,slot) if proposal else None,
                base,tuple(scores),vb,vc)
    if not enabled:
        return receipt("disabled")
    ti,vi=tuple(train_ids),tuple(validation_ids)
    if (min(len(ti),len(vi))<4 or any(type(i) is not int or i<0 for i in ti+vi)
            or len(set(ti+vi))!=len(ti+vi)):
        raise ValueError("disjoint episode IDs required")
    ds=tuple(destinations)
    if not 1<=len(ds)<=64 or any(type(d) is not int for d in ds) or len(set(ds))!=len(ds):
        raise ValueError("candidate budget")
    # Validate all proposals before spending any evaluator calls.
    candidates={d:genome.swap(source,slot,d) for d in sorted(ds)}
    rt=_response(reference_train,ti); rv=_response(reference_validation,vi,width=rt[0].shape[1])
    def score(g,ids,reference):
        on,off,traffic=_response(evaluate(g,ids),ids,width=reference[0].shape[1])
        ron,roff,_=reference
        delta=(on-off)-(ron-roff)
        return Score(g.targets[source][slot],float(np.mean(delta**2)),
                     float(np.mean((off-roff)**2)),float(np.mean(traffic)))
    def feasible(s,b):
        return s.sham_loss<=b.sham_loss+sham_tolerance and s.traffic<=b.traffic*max_traffic_ratio+1e-12
    base=score(genome,ti,rt)
    if base.effect_loss<=1e-12:
        return receipt("no_measurable_defect",base=base)
    scores=[score(g,ti,rt) for g in candidates.values()]
    ranked=sorted((s for s in scores if feasible(s,base)),key=lambda s:(s.effect_loss,s.destination))
    if not ranked:
        return receipt("no_budget_feasible_candidate",base=base,scores=scores)
    best=ranked[0]
    if (base.effect_loss-best.effect_loss)/base.effect_loss<min_gain:
        return receipt("weak_train_repair",best.destination,base,scores)
    if len(ranked)>1 and (ranked[1].effect_loss-best.effect_loss)/base.effect_loss<min_margin:
        return receipt("ambiguous_train_repair",best.destination,base,scores)
    vb=score(genome,vi,rv)
    vc=score(candidates[best.destination],vi,rv)
    if vb.effect_loss<=1e-12:
        return receipt("no_validation_defect",best.destination,base,scores,vb,vc)
    if not feasible(vc,vb):
        return receipt("validation_budget_or_sham_veto",best.destination,base,scores,vb,vc)
    if (vb.effect_loss-vc.effect_loss)/vb.effect_loss<min_gain:
        return receipt("validation_effect_veto",best.destination,base,scores,vb,vc)
    return receipt("accepted",best.destination,base,scores,vb,vc,candidates[best.destination])
