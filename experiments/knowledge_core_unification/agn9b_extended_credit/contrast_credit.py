"""AGN-9B followup: role-paired contrast covariance conditioning.
Whiten only actual delivered role-difference directions, not arbitrary
external embeddings. Common-mode identity and old witness span cannot
receive this update. Future physical admission remains authoritative.
"""
from __future__ import annotations
import numpy as np
from receptor import Receiver,DIM
from eligibility import truncated_delta
from consolidation import metabolic_budget
from pair_local import observed,local_endpoint

def conditioned_map(rows,protect,n,ridge=.10):
    p=np.asarray(protect,float).reshape(DIM,-1);P=np.eye(DIM)-p@p.T
    G=np.zeros((n,DIM));cov=np.zeros((DIM,DIM));norms=[]
    for df,dv in rows:
        f=P@np.asarray(df,float);v=np.asarray(dv,float)
        if f.shape!=(DIM,) or v.shape!=(n,) or not np.isfinite(np.r_[f,v]).all():raise ValueError('role-pair gradient ABI')
        norm=np.linalg.norm(f)
        if norm<1e-8:continue
        G+=np.outer(v,f);cov+=np.outer(f,f);norms.append(float(norm))
    scale=np.trace(cov)/max(1,len(norms));reg=max(1e-8,float(ridge)*scale)
    if ridge<=0:raise ValueError('positive ridge')
    M=np.linalg.solve(cov+reg*np.eye(DIM),G.T).T@P if norms else G
    return M,dict(contrast_rows=len(norms),mean_feature_delta=float(np.mean(norms)) if norms else 0.,mean_cov_scale=float(scale),ridge=reg,projected_gradient_norm=float(np.linalg.norm(M)),raw_gradient_norm=float(np.linalg.norm(G)))

def acquire_contrast(pairs,memories,rank=2,ridge=.10):
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context paired provenance')
    out=[];reports=[]
    for z,mem in enumerate(memories):
        rows=[];chem=[];stats=dict(events=0,reachable=0,nonzero=0,conflict=0)
        for i in range(0,len(pairs),2):
            v=[]
            for p in pairs[i:i+2]:
                ends=p['zones'].get(z)
                if ends is None:v.append(None);continue
                t,spread,_=observed(*ends);v.append((t,spread,ends))
            for j,e in enumerate(v):
                if e is None:continue
                t,spread,(a,b)=e;peer=v[1-j];t=.5*t
                if peer is not None:
                    pt,ps,_=peer;conflict=t*pt<0;stats['conflict']+=int(conflict.sum());t=np.where(conflict,0.,np.where(t==0,.5*pt,t));spread=np.maximum(spread,ps)
                ga,ra=local_endpoint(a,t,spread);gb,rb=local_endpoint(b,-t,spread)
                for k in ('events','reachable','nonzero'):stats[k]+=ra[k]+rb[k]
                if not(ra['nonzero'] or rb['nonzero']):continue
                fa,fb=(np.asarray(x['feature'],float) for x in (a,b));va=ga@fa/max(fa@fa,1e-30);vb=gb@fb/max(fb@fb,1e-30)
                df=fa-fb;dv=.5*(va-vb);rows.append((df,dv));chem.extend([a['chemistry'],b['chemistry']])
        ready=float(np.mean(chem)) if chem else 0.;budget=metabolic_budget(ready);G,r=conditioned_map(rows,mem.witness.basis,mem.stable.n,ridge)
        if budget['rank']:d,s=truncated_delta(G,mem.witness.basis.T,ready,rank=min(rank,budget['rank']),cap=.4)
        else:d,s=Receiver.zero(mem.stable.n),dict(protected_rank=mem.witness.rank,update_norm=0.,delta_rank=0,protected_error=0.)
        out.append(d);reports.append(dict(zone=z,readiness=ready,**stats,**r,**s))
    return out,reports
