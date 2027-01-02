"""Few-shot support selection and same-capacity affine corrections."""
from __future__ import annotations
import hashlib
import numpy as np
from .external_role_geometry import Cohort,RoleAffine
from .predictive_geometry_uncertainty import group_weights

SCALE_FLOOR=.05
RIDGES=(.01,.1,1.,10.)
BUDGETS=(2,4,8)


def support_indices(actor,activity,start,fit_groups,omitted,seed,budgets=BUDGETS):
    """Choose nested paired slots using only actor/activity/time inventory."""
    a=np.asarray(actor);k=np.asarray(activity);t=np.asarray(start)
    if a.shape!=k.shape or a.shape!=t.shape or a.ndim!=1:raise ValueError("metadata inventory")
    if len(set(fit_groups))!=len(fit_groups)or not budgets or any(b<1 for b in budgets):raise ValueError("explicit support budgets")
    by={}
    for g in fit_groups:
        ix=np.flatnonzero((a==g)&(k<=6)&(k!=omitted))
        r=np.random.default_rng(seed+int(g)*1009)
        labels=r.permutation(np.unique(k[ix]))
        queues={}
        for label in labels:
            # Sort by recorded timestamp, then permute using predeclared seed.
            q=ix[k[ix]==label];q=q[np.argsort(t[q],kind='stable')]
            queues[int(label)]=list(r.permutation(q))
        order=[]
        while any(queues.values()):
            for label in labels:
                q=queues[int(label)]
                if q:order.append(q.pop(0))
        if len(order)<max(budgets):raise ValueError("insufficient fixed support per actor")
        by[int(g)]=order
    return {int(b):np.array([i for g in fit_groups for i in by[int(g)][:b]],int)for b in budgets}


def physical_role_average_prior():
    return RoleAffine(np.zeros(12),np.ones(12),np.zeros(6),np.ones(6),np.vstack([np.eye(6)*.5]*2),np.zeros(6))


def support_digest(cohort):
    h=hashlib.sha256()
    for k in ('actor','activity','start','current','future'):
        v=np.ascontiguousarray(getattr(cohort,k),dtype='<i8'if k in ('actor','activity')else'<f8')
        h.update(k.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def select_support(cohort,idx):
    # Nothing outside the explicitly selected paired source/target support enters
    # low-shot fitting. Poison unselected arrays to prove exact extraction.
    ix=np.asarray(idx)
    if ix.ndim!=1 or not np.issubdtype(ix.dtype,np.integer)or len(np.unique(ix))!=len(ix)or np.any(ix<0)or np.any(ix>=len(cohort.actor)):raise ValueError("unique paired support slots")
    result=cohort.subset(ix);mask=np.ones(len(cohort.actor),bool);mask[ix]=False
    c=np.array(cohort.current,copy=True);f=np.array(cohort.future,copy=True)
    c[mask]=np.nan;f[mask]=np.nan
    proof=Cohort(cohort.actor[ix],cohort.activity[ix],cohort.start[ix],c[ix],f[ix])
    if support_digest(result)!=support_digest(proof):raise AssertionError("unselected FIT values leaked")
    return result,int(mask.sum())


def fit_local(x,y,g,ridge,prior=None,standardized=True):
    x=np.asarray(x,float);y=np.asarray(y,float);g=np.asarray(g)
    if x.shape!=(len(y),12)or y.ndim!=2 or y.shape[1]!=6 or g.shape!=(len(y),)or not np.isfinite(x).all()or not np.isfinite(y).all()or not np.isfinite(ridge)or ridge<=0:raise ValueError("small explicit paired support")
    w=group_weights(g);mx=w@x;my=w@y
    sx=np.maximum(np.sqrt(w@((x-mx)**2)),SCALE_FLOOR)if standardized else np.ones(12)
    sy=np.maximum(np.sqrt(w@((y-my)**2)),SCALE_FLOOR)if standardized else np.ones(6)
    X=np.c_[(x-mx)/sx,np.ones(len(x))];v=(y-my)/sy
    if prior is None:P=np.zeros((13,6))
    else:
        W,b=prior.prior_in(mx,sx,my,sy);P=np.r_[W,b[None,:]]
    A=np.linalg.solve((X*w[:,None]).T@X+ridge*np.eye(13),(X*w[:,None]).T@v+ridge*P)
    return RoleAffine(mx,sx,my,sy,A[:12],A[12])


def choose_local(x,y,g,prior=None,standardized=True):
    """Support-only participant LOAO; raw descriptor loss, no source evaluator."""
    if len(np.unique(g))<2:raise ValueError("at least two selected support actors")
    candidates=[]
    for ridge in RIDGES:
        vals=[]
        for actor in np.unique(g):
            test=g==actor
            m=fit_local(x[~test],y[~test],g[~test],ridge,prior,standardized)
            vals.append(float(np.mean((m.predict(x[test])-y[test])**2)))
        candidates.append((float(np.mean(vals)),ridge))
    val,ridge=min(candidates,key=lambda v:(v[0],v[1]))
    m=fit_local(x,y,g,ridge,prior,standardized)
    return m,dict(ridge=ridge,fit_cv_raw_mse=val,choices=candidates,numeric_bytes=m.nbytes,min_source_scale=float(m.sx.min()),min_target_scale=float(m.sy.min()))


def offset_only(prior,x,y,g):
    """Fit target support residual mean, retain exactly the frozen physical W."""
    x=np.asarray(x,float);y=np.asarray(y,float);g=np.asarray(g)
    w=group_weights(g);error=w@(y-prior.predict(x))
    return RoleAffine(prior.mx,prior.sx,prior.my+error,prior.sy,prior.W,prior.b)
