"""Provisional event eligibility: sparse observations may guide a fast
candidate but cannot alone earn a durable write. A disjoint physical CAL
is mandatory. Exclude the current phase from all teacher construction.
"""
import numpy as np
from receptor import Receiver,DIM,normal_residual
from eligibility import truncated_delta
from consolidation import metabolic_budget

def provisional_teacher(pairs,phase,z,n):
    by={}
    for p in pairs:
        if p["phase"]==phase or z not in p["zones"]:continue
        a,b=p["zones"][z]
        e=(a["spikes"]!=0).astype(float)-(b["spikes"]!=0).astype(float)
        by.setdefault(p["phase"],[]).append(e)
    if not by:return np.zeros(n)
    v=np.stack([np.sign(np.sum(x,axis=0)) for x in by.values()])
    count=np.count_nonzero(v,axis=0);balance=v.sum(0)
    # One independent physical vote gives at most half confidence; opposing
    # votes cancel. No evidence is exactly zero, not a random target.
    return np.divide(balance,np.maximum(2,count))

def endpoint(rec,teacher):
    t=np.asarray(teacher,float).reshape(-1);margin=np.asarray(rec["margin"],float).reshape(-1)
    slope=np.asarray(rec["slope"],float).reshape(-1);sd=np.asarray(rec["sd"],float).reshape(-1)
    opened=np.asarray(rec["open"],bool).reshape(-1);f=np.asarray(rec["feature"],float)
    g=float(rec["radius"])*np.sin(float(rec["angle"]));chem=float(rec["chemistry"])
    if not(t.shape==margin.shape==slope.shape==sd.shape==opened.shape) or f.shape!=(DIM,) or not np.isfinite(np.concatenate([t,margin,slope,sd,f])).all() or np.any(abs(t)>1.) or not 0<=chem<=1 or not g>=0:
        raise ValueError("physical eligibility ABI")
    width=np.sqrt(sd**2+(.55*abs(slope)*g)**2+.025**2)
    guard=.25*width;residual=np.clip((guard-np.sign(t)*margin)/width,0.,1.)
    near=np.exp(-.5*(margin/width)**2)
    raw=t*slope*g*residual*near*opened*chem
    return np.outer(normal_residual(raw,rec["basis"]),f),int(np.count_nonzero(abs(raw)>1e-10))

def acquire_fast(pairs,memories):
    out=[];reports=[]
    for z,m in enumerate(memories):
        n=m.stable.n;G=np.zeros((n,DIM));cache={};chem=[];confidence=[];support=0;qualified=0;votes=0
        for p in pairs:
            if z not in p["zones"]:continue
            ph=p["phase"]
            if ph not in cache:cache[ph]=provisional_teacher(pairs,ph,z,n)
            t=cache[ph];votes=max(votes,int(np.count_nonzero(t)))
            if not np.any(t):continue
            for r,sign in zip(p["zones"][z],(1.,-1.),strict=True):
                g,k=endpoint(r,sign*t)
                if k:
                    G+=g;support+=k;qualified+=1;chem.append(r["chemistry"]);confidence.append(float(np.mean(abs(t[t!=0]))))
        ready=float(np.mean(chem)) if chem else 0.
        conf=float(np.mean(confidence)) if confidence else 0.
        b=metabolic_budget(ready)
        if b["rank"]:
            d,r=truncated_delta(G,m.witness.basis.T,ready,rank=b["rank"])
        else:
            d=Receiver.zero(n);r=dict(protected_rank=m.witness.rank,update_norm=0.,delta_rank=0,protected_error=0.)
        raw_norm=d.norm;d=d.scaled(conf);r["update_norm"]=d.norm;r["delta_rank"]=d.rank
        out.append(d);reports.append(dict(zone=z,readiness=ready,confidence=conf,raw_update_norm=raw_norm,eligible_cells=support,qualified_endpoints=qualified,
            max_voted_cells=votes,gradient_norm=float(np.linalg.norm(G)),**r))
    return out,reports
