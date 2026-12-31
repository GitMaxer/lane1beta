"""M121 independent-CAL adaptive output rank of a physical chart.

Use only measured FIT input/output pairs and independent CAL pairs.
Select smallest output residual rank within a fixed tolerance of best
CAL relative error. Mean remains; only predictive deviations are
projected. No source label discovery, no held selection.
"""
import numpy as np
from .goal_context_owner import Chart
from .cue_grounded_refinement import relmse

def fit_lowrank(state,goal,x,y,q,z,groups,*,relative_tolerance=.05):
    x,y,q,z=map(lambda a:np.asarray(a,float),(x,y,q,z))
    if x.ndim!=2 or y.shape!=x.shape or q.ndim!=2 or q.shape[1]!=x.shape[1] or z.shape!=q.shape or len(x)<2 or len(q)<2 or not all(np.isfinite(a).all() for a in (x,y,q,z)) or not 0<=relative_tolerance<=.2:raise ValueError('independent finite physical FIT/CAL')
    mu=x.mean(0);mean=y.mean(0);xc=x-mu;yc=y-mean
    flat=float(np.mean(relmse(mean,z)));opts=[(flat,0,0.,np.empty((0,x.shape[1])))]
    for ridge in (.1,1.,10.):
        a=np.linalg.solve(xc@xc.T+ridge*np.eye(len(x)),yc)
        _,sing,vh=np.linalg.svd(a,full_matrices=False)
        rank=int(np.sum(sing>max(float(sing.max())*1e-10,1e-12)))
        for k in range(1,rank+1):
            b=vh[:k];aa=(a@b.T)@b;v=mean+((q-mu)@xc.T)@aa
            opts.append((float(np.mean(relmse(v,z))),k,ridge,aa))
    best=min(v[0] for v in opts);allow=best*(1.+relative_tolerance)+1e-12
    score,k,r,a=min((v for v in opts if v[0]<=allow),key=lambda v:(v[1],v[0],v[2]))
    c=Chart(state,goal,tuple(mu),tuple(mean),tuple(map(tuple,xc)) if k else (),tuple(map(tuple,a)) if k else (),tuple(groups),r)
    return c,dict(rank=k,cal_error=score,best_cal=best,flat_cal=flat,relative_tolerance=relative_tolerance)
