"""AGN-9B followup: count-neutral *proposals* from witnessed role events.
No fabricated events are used as evidence; prospective opposite crossings
are proposals calculated from observed local margins/slopes. Only physically
emitted events in disjoint CAL/HELD can qualify them.
"""
from __future__ import annotations
import numpy as np
from receptor import Receiver,DIM,normal_residual
from eligibility import truncated_delta
from consolidation import metabolic_budget
from pair_local import observed

def balanced_endpoint(rec,teacher,spread,max_pairs=4,reach_factor=.55):
    m=np.asarray(rec['margin'],float);s=np.asarray(rec['slope'],float);sd=np.asarray(rec['sd'],float);o=np.asarray(rec['open'],bool);sp=np.asarray(rec['spikes'])!=0;f=np.asarray(rec['feature'],float);t=np.asarray(teacher,float)
    g=float(rec['radius'])*np.sin(float(rec['angle']));chem=float(rec['chemistry'])
    if not(t.shape==m.shape==s.shape==sd.shape==o.shape==sp.shape==spread.shape) or f.shape!=(DIM,) or not np.isfinite(np.concatenate([m,s,sd,t,spread,f])).all() or np.any(abs(t)>1) or not 0<=chem<=1 or not g>=0:raise ValueError('balanced receipt ABI')
    # Match the two directions of desired *changes* using only observed
    # sister-context events as role evidence. An open, emitted event can
    # be moved only if actual slope/tangent reach supports it.
    consistent=((m>=0)==sp)&o&(abs(s)>1e-10)
    width=np.sqrt(sd**2+spread**2+.025**2)
    local_reach=abs(s)*g*reach_factor
    requested=(abs(m)+.10*width)/(local_reach+1e-30)
    qualify=consistent&(requested<=1.)&(chem>0)&(g>1e-12)
    up=np.flatnonzero((t>0)&~sp&qualify);down=np.flatnonzero((t<0)&sp&qualify)
    # Order exclusively by actually measured crossing distance, then index.
    up=up[np.lexsort((up,requested[up]))];down=down[np.lexsort((down,requested[down]))]
    k=min(len(up),len(down),max_pairs);raw=np.zeros(len(m))
    if k:
        idx=np.concatenate([up[:k],down[:k]])
        # Conductance innovation needed per selected cell, normalized by
        # local availability. Equal scheduled count, not forced events.
        target=np.sign(t[idx])*.10*width[idx];needed=(target-m[idx])/(s[idx]*g)
        raw[idx]=needed*chem*abs(t[idx])
    return np.outer(normal_residual(raw,rec['basis']),f),dict(up=int(len(up)),down=int(len(down)),pairs=int(k),supported=int(np.count_nonzero(t)),reachable=int(np.count_nonzero(qualify&(t!=0))))

def acquire_balanced(pairs,memories,rank=2):
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('paired phase provenance')
    out=[];reports=[]
    for z,mem in enumerate(memories):
        G=np.zeros((mem.stable.n,DIM));chem=[];stats={k:0 for k in ('up','down','pairs','supported','reachable','conflict')}
        for i in range(0,len(pairs),2):
            v=[]
            for p in pairs[i:i+2]:
                if z not in p['zones']:v.append(None);continue
                ends=p['zones'][z];t,spread,_=observed(*ends);v.append((t,spread,ends))
            if any(e is None for e in v):continue
            for j,(t,spread,ends) in enumerate(v):
                peer,ps,_=v[1-j];conflict=t*peer<0;stats['conflict']+=int(conflict.sum());teacher=np.where(conflict,0.,.5*peer)
                for r,sign in zip(ends,(1.,-1.),strict=True):
                    grad,stat=balanced_endpoint(r,sign*teacher,np.maximum(spread,ps))
                    for k,x in stat.items():stats[k]+=x
                    if stat['pairs']:G+=grad;chem.append(r['chemistry'])
        ready=float(np.mean(chem)) if chem else 0.;budget=metabolic_budget(ready)
        if budget['rank']:d,s=truncated_delta(G,mem.witness.basis.T,ready,rank=min(rank,budget['rank']),cap=.4)
        else:d,s=Receiver.zero(mem.stable.n),dict(protected_rank=mem.witness.rank,update_norm=0.,delta_rank=0,protected_error=0.)
        out.append(d);reports.append(dict(zone=z,readiness=ready,gradient_norm=float(np.linalg.norm(G)),**stats,**s))
    return out,reports
