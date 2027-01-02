"""Source-only confidence, exact quota and calibration threshold; no target fit."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def margin(da,db):
    a=np.asarray(da,float);b=np.asarray(db,float)
    if a.shape!=b.shape or not np.isfinite(a).all()or not np.isfinite(b).all()or np.any(a<0)or np.any(b<0):raise ValueError("finite nonnegative source distances")
    return (b-a)/np.maximum(a+b,1e-12)


def agreement_confidence(m1,m2):
    a=np.asarray(m1,float);b=np.asarray(m2,float)
    if a.shape!=b.shape or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError("finite source margins")
    lo=np.minimum(abs(a),abs(b));hi=np.maximum(abs(a),abs(b));reliable=lo>.05
    agree=reliable&(np.sign(a)==np.sign(b));disagree=reliable&(~agree)
    return np.where(agree,1+lo,np.where(disagree,-lo,.5*hi)),agree,disagree


def exact_mask(scores,groups,coverage):
    p=np.asarray(scores,float);g=np.asarray(groups)
    if p.ndim!=1 or p.shape!=g.shape or not len(p)or not np.isfinite(p).all()or not 0<coverage<=1:raise ValueError("finite source priorities")
    mask=np.zeros(len(p),bool)
    for a in np.unique(g):
        ix=np.flatnonzero(g==a);n=int(np.floor(coverage*len(ix)))
        order=np.lexsort((ix,-p[ix]));mask[ix[order[:n]]]=True
        if np.sum(mask[ix])!=n:raise AssertionError("equal query budget")
    return mask


@dataclass(frozen=True)
class ConfidenceCut:
    score:float
    tie:float
    cal_count:int
    cal_rows:int

    def apply(self,scores,ties):
        s=np.asarray(scores,float);u=np.asarray(ties,float)
        if s.shape!=u.shape or s.ndim!=1 or not np.isfinite(s).all()or not np.isfinite(u).all():raise ValueError("finite confidence priorities")
        return (s>self.score)|((s==self.score)&(u<=self.tie))


def fit_cut(scores,ties,coverage):
    s=np.asarray(scores,float);u=np.asarray(ties,float)
    if s.shape!=u.shape or s.ndim!=1 or not len(s)or not np.isfinite(s).all()or not np.isfinite(u).all()or len(np.unique(u))!=len(u)or not 0<coverage<=1:raise ValueError("finite unique CAL tie slots")
    n=int(np.floor(coverage*len(s)))
    if not n:raise ValueError("insufficient CAL coverage budget")
    order=np.lexsort((u,-s));idx=order[n-1]
    cut=ConfidenceCut(float(s[idx]),float(u[idx]),n,len(s))
    if int(cut.apply(s,u).sum())!=n:raise AssertionError("exact CAL confidence order")
    return cut


def risk(pred,teacher,valid,mask,groups):
    p=np.asarray(pred,float);t=np.asarray(teacher,float);v=np.asarray(valid,bool);m=np.asarray(mask,bool);g=np.asarray(groups)
    if not (p.shape==t.shape==v.shape==m.shape==g.shape)or p.ndim!=1 or not np.isfinite(p).all()or not np.isfinite(t).all():raise ValueError("held evaluator inventory")
    # Unsupported teacher zero credit, never pretend a definitive observation.
    correct=np.where(p*t>1e-12,1.,np.where(abs(p*t)<=1e-12,.5,0.))*v
    groups_seen=np.unique(g)
    per={};per_def={}
    for a in groups_seen:
        ix=m&(g==a);d=ix&v
        if ix.any():per[str(a)]=1-float(np.mean(correct[ix]))
        if d.any():per_def[str(a)]=1-float(np.mean(correct[d]))
    return dict(rows=len(m),accepted=int(m.sum()),accepted_definite=int(np.sum(m&v)),accepted_unsupported=int(np.sum(m&~v)),coverage=float(np.mean(m)),
      conservative_risk=float(np.mean(list(per.values())))if per else None,definite_risk=float(np.mean(list(per_def.values())))if per_def else None,per_actor=per,per_definite_actor=per_def,
      actor_groups_with_acceptance=len(per),actor_risk_min=min(per.values())if per else None,actor_risk_max=max(per.values())if per else None)
