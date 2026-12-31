"""Bounded probabilistic authority alongside exact factual ReferenceLease.
The set is an inference, not a fact. Independent CAL calibrates coverage;
GUARD vetoes unsupported contexts. Unknown/ambiguous never emits a token.
Geometry uses the original deterministic calibration without fitting on HELD.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from .authority import issue,issued,current
from .context_reference_lease import ReferenceLease,ALL,frame_arrays,fields
from .wave22_uncertainty import conformal_quantile,metrics,extract
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class ProbabilisticLease:
    calibration:object
    references:tuple
    source_pin:str
    owner_pin:str
    theta:tuple
    axes:tuple
    locations:tuple
    original_pin:str
    q:tuple
    support:tuple
    guard:tuple
    alpha:float
    def digest(self):
        return sha256(json.dumps(dict(calibration=self.calibration.digest(),references=self.references,pin=self.source_pin,owner=self.owner_pin,theta=self.theta,axes=self.axes,locations=self.locations,original=self.original_pin,q=self.q,support=self.support,guard=self.guard,alpha=self.alpha),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def compile(source,original,cohorts,*,alpha=.1,min_support=6,min_guard_coverage=.85):
    require(type(original)is ReferenceLease and issued(original) and issued(original.calibration),'verified old calibration')
    require(source.model.current(source.owner) and source.axes==original.axes and source.locations==original.locations and source.model.topology==original.theta,'current fixed theta')
    require(0<alpha<1 and type(min_support)is int and min_support>=2 and 0<min_guard_coverage<=1,'fixed policy')
    q=[];support=[];guards=[]
    for c in range(3):
        F=extract(source.owner,cohorts[c][0],source,'fit',c);C=extract(source.owner,cohorts[c][1],source,'validate',c);G=extract(source.owner,cohorts[c][2],source,'validate',c)
        require(len(set(r[2]for r in F+C+G))==len(F+C+G),'source-disjoint confidence evidence')
        counts={k:sum(r[0]==k for r in F)for k in ALL if k[2]==c}
        support.extend((k,n,n>=min_support)for k,n in counts.items())
        if not source.model.qualified[c]:
            q.append(1.);guards.append((c,False,0,len(G),0,0));continue
        P={k:source.posterior(k)for k in counts}
        cal=conformal_quantile([P[k]for k,_,_ in C],np.array([z for _,z,_ in C]),alpha)
        stats=metrics([P[k]for k,_,_ in G],[z for _,z,_ in G],cal)
        ok=stats['covered']/len(G)>=min_guard_coverage
        q.append(cal);guards.append((c,ok,stats['covered'],len(G),stats['singleton'],stats['singleton_correct']))
    return issue(ProbabilisticLease(original.calibration,original.references,source.model.source_pin,source.owner.digest(),source.model.topology,source.axes,source.locations,original.digest(),tuple(q),tuple(support),tuple(guards),alpha))

def query(source,lease,key):
    require(type(lease)is ProbabilisticLease and current(lease,source,lease.source_pin) and source.owner.digest()==lease.owner_pin and source.model.topology==lease.theta and source.axes==lease.axes and source.locations==lease.locations,'current probabilistic authority')
    if key not in ALL:return 'unsupported',None,None
    c=key[2]
    if not lease.guard[c][1] or not dict((k,ok)for k,n,ok in lease.support)[key]:return 'unqualified',None,None
    p=np.asarray(source.posterior(key));ps=tuple(map(int,np.flatnonzero(p>=1-lease.q[c]-1e-12)))
    if not ps:return 'unqualified',None,None
    status,z=frame_arrays(lease.calibration,fields(source,lease,key))
    if status!='encoded':return status,None,None
    return ('candidate_singleton'if len(ps)==1 else 'inferred_uncertain'),ps,z
