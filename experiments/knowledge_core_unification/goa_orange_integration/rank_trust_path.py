"""Finite explicit score-linear ranking retention, detached numerical policy."""
from collections import defaultdict
from dataclasses import dataclass,field
from fractions import Fraction as F
import numpy as np

def _f(x):return F.from_float(float(x))
_U=F(1,1<<52)
@dataclass(frozen=True)
class ProtectedRanking:
    scores:tuple
    delta:tuple

@dataclass(frozen=True)
class CreditRanking:
    scores:tuple
    delta:tuple
    observed:int
    group:str

@dataclass(frozen=True)
class TrustCap:
    status:str
    alpha:float
    boundary_checks:int
    restricting_row:int|None
    exact_cap:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class TrustStep:
    status:str
    cap:TrustCap
    alpha:float
    baseline_mrr:float
    calibration_mrr:float
    ideal_intervals:int
    protected_unchanged:bool
    execution_permitted:bool=field(default=False,init=False)

def _values(scores,delta):
    if type(scores)is not tuple or type(delta)is not tuple or not 1<=len(scores)==len(delta)<=256:
        raise ValueError('bounded explicit candidate score path')
    s=np.asarray(scores,dtype=np.float64);d=np.asarray(delta,dtype=np.float64)
    if s.shape!=d.shape or s.ndim!=1 or not np.isfinite(s).all()or not np.isfinite(d).all()or max(abs(s).max(),abs(d).max())>1e12:raise ValueError('bounded finite ranking path')
    return s,d

def apply_score_step(old,delta,alpha,*,enabled=True):
    s,d=_values(old,delta)
    if type(enabled)is not bool or not np.isfinite(alpha)or not 0<=alpha<=1:raise ValueError('bounded explicit score step')
    if not enabled or alpha==0:return s.copy()
    return s+float(alpha)*d

def _top(s,k):
    n=len(s)
    if k>=n:return set(range(n))
    ix=np.argsort(s,kind='stable')[:k]
    return set(map(int,ix))

def protected_rank_cap(rows,*,topk=1,max_alpha=1.,max_pairs=262144):
    if type(rows)is not tuple or not 1<=len(rows)<=4096 or any(type(r)is not ProtectedRanking for r in rows)or type(topk)is not int or not 1<=topk<=256 or not np.isfinite(max_alpha)or not 0<=max_alpha<=1 or type(max_pairs)is not int or not 1<=max_pairs<=1048576:
        raise ValueError('bounded finite protected rank inventory')
    v=[_values(r.scores,r.delta)for r in rows]
    if sum(min(topk,len(s))*(len(s)-min(topk,len(s)))for s,d in v)>max_pairs:
        return TrustCap('boundary_budget_refused',0.,0,None,(0,1))
    cap=_f(max_alpha);checks=0;restrict=None
    for i,(scores,delta)in enumerate(v):
        inside=_top(scores,topk);outside=set(range(len(scores)))-inside
        S=tuple(map(_f,scores));D=tuple(map(_f,delta))
        for a in sorted(inside):
            for b in sorted(outside):
                checks+=1;gap=S[b]-S[a];drift=D[b]-D[a]
                pad=32*_U*(abs(S[b])+abs(S[a])+abs(D[b])+abs(D[a])+1)
                if gap<=pad:
                    cap=F(0);restrict=i
                elif drift<0:
                    upper=(gap-pad)/(-drift)
                    if upper<cap:cap=max(F(0),upper);restrict=i
    a=float(cap)
    # Strictly inward if conversion rounded above exact rational bound.
    if _f(a)>cap:a=float(np.nextafter(a,0.))
    if a>0 and any(_top(s,topk)!=_top(apply_score_step(tuple(s),tuple(d),a),topk)for s,d in v):
        return TrustCap('float_rank_guard_refused',0.,checks,restrict,(0,1))
    return TrustCap('finite_rank_path_only'if a>0 else'no_positive_certified_step',a,checks,restrict,(cap.numerator,cap.denominator))

def _weighted_mrr(rows,a):
    groups=defaultdict(list)
    for r in rows:
        s=apply_score_step(r.scores,r.delta,a);rank=int((s<=s[r.observed]).sum());groups[r.group].append(F(1,rank))
    return sum((sum(v,F(0))/len(v)for v in groups.values()),F(0))/len(groups)

def select_rank_trust_step(protected,calibration,*,topk=1,max_alpha=1.,max_pairs=262144,max_events=262144):
    if type(calibration)is not tuple or not 1<=len(calibration)<=4096 or any(type(r)is not CreditRanking or type(r.group)is not str or not 1<=len(r.group)<=256 or type(r.observed)is not int or not 0<=r.observed<len(r.scores)for r in calibration):
        raise ValueError('typed separate observed calibration rank inventory')
    if type(max_events)is not int or not 1<=max_events<=1048576:raise ValueError('bounded rank event budget')
    v=[_values(r.scores,r.delta)for r in calibration];cap=protected_rank_cap(protected,topk=topk,max_alpha=max_alpha,max_pairs=max_pairs)
    baseline=_weighted_mrr(calibration,0.)
    def refused(status):return TrustStep(status,cap,0.,float(baseline),float(baseline),0,True)
    if cap.alpha==0:return refused(cap.status)
    if sum(len(s)-1 for s,d in v)>max_events:return refused('calibration_event_budget_refused')
    C=_f(cap.alpha);counts=defaultdict(int)
    for r in calibration:counts[r.group]+=1
    w=[F(1,len(counts)*counts[r.group])for r in calibration]
    ranks=[];events=defaultdict(list)
    # Exact event calculus on affine true-vs-other differences, right of zero.
    for i,(r,(s,d))in enumerate(zip(calibration,v,strict=True)):
        S=tuple(map(_f,s));D=tuple(map(_f,d));obs=r.observed;rank=1
        for j in range(len(s)):
            if j==obs:continue
            base=S[j]-S[obs];slope=D[j]-D[obs]
            if base<0 or (base==0 and slope<=0):rank+=1
            if slope!=0:
                t=-base/slope
                if 0<t<C:events[t].append((i,-1 if slope>0 else 1))
        ranks.append(rank)
    current=sum((z/F(r)for z,r in zip(w,ranks)),F(0));prev=F(0);intervals=[]
    for t,changes in sorted(events.items()):
        intervals.append((current,(prev+t)/2))
        for i,inc in changes:
            current-=w[i]/ranks[i];ranks[i]+=inc
            if ranks[i]<1:raise ValueError('invalid calibration rank event')
            current+=w[i]/ranks[i]
        prev=t
    intervals.append((current,(prev+C)/2))
    # Exact ideal interval scores; re-evaluate actual FP scores at the
    # strongest 64 candidates, plus endpoints. Choose smallest alpha on ties.
    choices=[0.,cap.alpha]
    for ideal,a in sorted(intervals,key=lambda z:(-z[0],z[1]))[:64]:
        choices.append(min(cap.alpha,max(0.,float(a))))
    scored=tuple((_weighted_mrr(calibration,a),a)for a in sorted(set(choices)))
    best,alpha=max(scored,key=lambda z:(z[0],-z[1]))
    safe=all(_top(np.array(r.scores),topk)==_top(apply_score_step(r.scores,r.delta,alpha),topk)for r in protected)
    if not safe:return refused('float_rank_guard_refused')
    return TrustStep('finite_calibration_step_only'if alpha>0 else'no_calibration_improvement',cap,alpha,float(baseline),float(best),len(intervals),True)
