"""Finite source-zone-specific rank trust, detached research policy."""
from dataclasses import dataclass
import numpy as np
from .predictive_geometry_uncertainty import group_weights

def gate_value(x,known,revised):
    x=np.asarray(x,float);known=np.asarray(known,float);revised=np.asarray(revised,float)
    if x.ndim!=2 or known.ndim!=2 or revised.ndim!=2 or x.shape[1]!=known.shape[1]or x.shape[1]!=revised.shape[1]or len(revised)!=3 or not len(known)or not np.isfinite(np.r_[x.ravel(),known.ravel(),revised.ravel()]).all():raise ValueError("finite explicit three revised source charts")
    a=np.min(np.sum((x[:,None]-known[None])**2,axis=2),axis=1);dd=np.sum((x[:,None]-revised[None])**2,axis=2)
    b=np.min(dd,axis=1);z=np.argmin(dd,axis=1)
    return b/np.maximum(a+b,1e-12),z

def assign(x,known,revised,threshold):
    v,z=gate_value(x,known,revised)
    return np.where(v<=threshold,z,-1)

def fit_gate(x,known,revised,actors,is_new):
    v,z=gate_value(x,known,revised);a=np.asarray(actors);m=np.asarray(is_new,bool)
    if not m.any()or m.all():raise ValueError("separate old/new CAL")
    w0=group_weights(a[~m]);w1=group_weights(a[m]);opts=[]
    for th in (.25,.35,.45,.55,.65,.75):
        c=float(w1@(v[m]<=th));f=float(w0@(v[~m]<=th));opts.append(dict(threshold=th,new=c,old=f,qualified=bool(f<=.35)))
    good=[r for r in opts if r['qualified']]
    best=max(good,key=lambda r:(r['new'],-r['old'],-r['threshold']))if good else dict(threshold=-1.)
    return best['threshold'],opts

def fit_caps(inv,base,delta,zone,old,new,trust,k=3):
    zone=np.asarray(zone,int);old=np.asarray(old,bool);new=np.asarray(new,bool)
    if base.shape!=inv.mask.shape or delta.shape!=base.shape or zone.shape!=(len(inv.x),)or old.shape!=zone.shape or new.shape!=zone.shape or np.any(old&new)or np.any(zone< -1)or np.any(zone>=k):raise ValueError("explicit disjoint finite calibration zones")
    alphas=np.zeros(k);records=[]
    for z in range(k):
        oldidx=np.flatnonzero(old&(zone==z));newidx=np.flatnonzero(new&(zone==z))
        no=len(set(inv.actor[oldidx]));nn=len(set(inv.actor[newidx]))
        info=dict(zone=z,old_queries=len(oldidx),new_queries=len(newidx),old_groups=no,new_groups=nn)
        if no<2 or nn<2:
            records.append(dict(info,status='insufficient_independent_groups',alpha=0.,cap=0.,checks=0,intervals=0));continue
        P=tuple(trust.ProtectedRanking(tuple(map(float,base[i,inv.mask[i]])),tuple(map(float,delta[i,inv.mask[i]])))for i in oldidx)
        C=[]
        for i in np.flatnonzero(new):
            m=inv.mask[i];cols=np.flatnonzero(m);ref=int(np.flatnonzero(cols==inv.t[i])[0]);d=tuple(map(float,delta[i,m]))if zone[i]==z else (0.,)*len(cols)
            C.append(trust.CreditRanking(tuple(map(float,base[i,m])),d,ref,str(int(inv.actor[i]))))
        q=trust.select_rank_trust_step(P,tuple(C));alphas[z]=q.alpha
        records.append(dict(info,status=q.status,alpha=q.alpha,cap=q.cap.alpha,checks=q.cap.boundary_checks,intervals=q.ideal_intervals,cal_before=q.baseline_mrr,cal_after=q.calibration_mrr))
    return alphas,records

def apply_caps(base,delta,zone,alphas):
    s=np.array(base,copy=True);zone=np.asarray(zone);a=np.asarray(alphas)
    if s.shape!=delta.shape or zone.shape!=(len(s),)or np.any(zone>=len(a))or np.any(zone< -1)or not np.isfinite(a).all()or np.any((a<0)|(a>1)):raise ValueError("bounded gate and step")
    for z in range(len(a)):
        if a[z]>0:
            m=zone==z;s[m]+=float(a[z])*delta[m]
    return s
