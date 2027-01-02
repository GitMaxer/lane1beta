"""FIT-only cross-phase contrast credit. No absolute sister spike target.
A spike difference previously observed in another phase establishes role
orientation; an actual current relative margin and locally reachable
individual threshold are required to propose a correction.
"""
import numpy as np
from receptor import Receiver,DIM
from eligibility import truncated_delta
from sealed_fiber import Fiber

def observed(a,b):
    # Actual emitted bits are authoritative; open and local monotonicity
    # required at both endpoints for a physically attributable witness.
    x=(a["spikes"]!=0).astype(float)-(b["spikes"]!=0).astype(float)
    valid=a["open"]&b["open"]&a["inv"]["cert"]&b["inv"]["cert"]
    valid&=(abs(a["slope"])>1e-10)&(abs(b["slope"])>1e-10)
    return np.where(valid,x,0.)

def endpoint(rec,seal):
    inv=rec["inv"];Q=rec["basis"];n=len(seal)
    if Q.shape!=(n,3) or inv["coef"]<=1e-12 or rec["chemistry"]<=0:return None
    d=inv["direction"];b=Fiber(d,Q[:,0],Q[:,2],rec["open"]&~seal)
    if not b.active:return None
    lo,hi=b.bounds()
    # Box-intersected coordinate envelope: individual necessary feasibility,
    # not a simultaneous admissible perturbation. Only used after actual FIT.
    center=inv["base"]+inv["coef"]*d
    l=np.maximum(0.,center+inv["coef"]*lo)
    h=np.minimum(8.,center+inv["coef"]*hi)
    return b,inv["predict"](l),inv["predict"](h)

def acquire_zone(pairs,z,n,cap=.4):
    if len(pairs)%2 or any(pairs[i]["phase"]!=pairs[i+1]["phase"] for i in range(0,len(pairs),2)):
        raise ValueError("context quartet provenance")
    seal=np.zeros(n,bool);features=[];votes={}
    rows=[p for p in pairs if z in p["zones"]]
    for i in range(0,len(pairs),2):
        a,b=[p["zones"].get(z) for p in pairs[i:i+2]]
        if a is None or b is None:continue
        for x,y in zip(a,b,strict=True):
            seal|=(x["spikes"]!=0)!=(y["spikes"]!=0)
            features.append(x["feature"]-y["feature"])
    # Do not train on a role orientation contradicted anywhere in FIT.
    for p in rows:
        t=observed(*p["zones"][z])
        pos,neg=votes.setdefault(p["phase"],(np.zeros(n,bool),np.zeros(n,bool)))
        pos|=t>0;neg|=t<0
    G=np.zeros((n,DIM));chem=[];stats=dict(zone=z,sealed_cells=int(seal.sum()),
        context_pairs=len(features),role_witness_cells=0,relative_slots=0,
        eligible_slots=0,gradient_endpoints=0,free_fibers=0)
    for p in rows:
        recs=p["zones"][z]
        prev=[v for ph,v in votes.items() if ph!=p["phase"]]
        if not prev:continue
        pos=np.sum([v[0] for v in prev],axis=0);neg=np.sum([v[1] for v in prev],axis=0)
        own_pos,own_neg=votes[p["phase"]]
        t=np.where((pos>0)&(neg==0)&~own_neg,1.,np.where((neg>0)&(pos==0)&~own_pos,-1.,0.))
        t[seal]=0.
        stats["role_witness_cells"]=max(stats["role_witness_cells"],int(np.count_nonzero(t)))
        a,b=recs
        valid=(t*(a["margin"]-b["margin"])>2e-6)&(t!=0)&a["open"]&b["open"]&a["inv"]["cert"]&b["inv"]["cert"]
        valid &= (a["spikes"]!=0)==(b["spikes"]!=0)
        stats["relative_slots"]+=int(valid.sum())
        if not valid.any():continue
        confidence=np.minimum(1.,.5*(pos+neg))
        for rec,sign in zip(recs,(t,-t),strict=True):
            ep=endpoint(rec,seal)
            if ep is None:continue
            fiber,ml,mh=ep;stats["free_fibers"]+=1
            sp=rec["spikes"]!=0;slope=rec["slope"];inv=rec["inv"]
            missing=((sign>0)&~sp)|((sign<0)&sp)
            reach=np.where(sign>0,mh,-ml)
            ok=valid&missing&(reach>2e-6)&(abs(slope)>1e-10)
            stats["eligible_slots"]+=int(ok.sum())
            if not ok.any():continue
            # The actual derivative steers the local threshold margin. No
            # observed peer's absolute value or desired token is copied.
            width=np.sqrt(np.asarray(rec.get("sd",np.zeros(n)))**2+.025**2)
            raw=sign*slope*inv["coef"]*confidence*rec["chemistry"]*ok*np.exp(-.5*(rec["margin"]/width)**2)
            grad=inv["state_weight"]*fiber.tangent(raw)
            G+=np.outer(grad,rec["feature"])
            chem.append(rec["chemistry"]);stats["gradient_endpoints"]+=1
    ready=float(np.mean(chem)) if chem else 0.
    # Context-difference features have norm <=2. Use normalized directions
    # (truncated_delta validates protected features via Receiver.respond).
    protect=[v/max(1.,np.linalg.norm(v)) for v in features]
    delta,r=truncated_delta(G,protect,ready,rank=2,cap=cap)
    stats.update(r,readiness=ready,gradient_norm=float(np.linalg.norm(G)))
    return delta,seal,stats
