"""AGN-9B opt-in contrast credit projected away from witnessed context
differences. This constrains only the experimental correction, never the
native representation or context complement. No physical admission here.
"""
import numpy as np
from receptor import DIM,Receiver
from eligibility import truncated_delta
from consolidation import metabolic_budget
from pair_local import observed,local_endpoint
from contrast_credit import conditioned_map

def orthonormal_union(witness,nuisance):
    p=np.asarray(witness,float).reshape(DIM,-1);f=np.asarray(nuisance,float).reshape(-1,DIM).T
    if not(np.isfinite(p).all() and np.isfinite(f).all()):raise ValueError('finite nuisance')
    if f.shape[1]==0:return p,0
    r=f-p@(p.T@f);u,s,_=np.linalg.svd(r,full_matrices=False);k=int((s>1e-10*max(1.,s[0])).sum())
    q=u[:,:k]-p@(p.T@u[:,:k]);q=np.linalg.qr(q,mode='reduced')[0] if k else np.empty((DIM,0));return np.concatenate([p,q],axis=1),k

def acquire_guarded(pairs,memories,rank=2,ridge=.10):
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context paired provenance')
    out=[];reports=[]
    for z,mem in enumerate(memories):
        rows=[];nuis=[];chem=[];stats=dict(events=0,reachable=0,nonzero=0,conflict=0,context_witnesses=0)
        for i in range(0,len(pairs),2):
            v=[]
            for p in pairs[i:i+2]:
                ends=p['zones'].get(z)
                if ends is None:v.append(None);continue
                t,spread,_=observed(*ends);v.append((t,spread,ends))
            if all(e is not None for e in v):
                for a,c in zip(v[0][2],v[1][2],strict=True):
                    # Observe true context contrast on unchanged ordered role.
                    sign,_,_=observed(a,c)
                    if np.any(sign):nuis.append(np.asarray(a['feature'])-np.asarray(c['feature']));stats['context_witnesses']+=1
            for j,e in enumerate(v):
                if e is None:continue
                t,spread,(a,b)=e;peer=v[1-j];t=.5*t
                if peer is not None:
                    pt,ps,_=peer;conflict=t*pt<0;stats['conflict']+=int(conflict.sum());t=np.where(conflict,0.,np.where(t==0,.5*pt,t));spread=np.maximum(spread,ps)
                ga,ra=local_endpoint(a,t,spread);gb,rb=local_endpoint(b,-t,spread)
                for k in ('events','reachable','nonzero'):stats[k]+=ra[k]+rb[k]
                if not(ra['nonzero'] or rb['nonzero']):continue
                fa,fb=(np.asarray(x['feature'],float) for x in (a,b));va=ga@fa/max(fa@fa,1e-30);vb=gb@fb/max(fb@fb,1e-30)
                rows.append((fa-fb,.5*(va-vb)));chem.extend([a['chemistry'],b['chemistry']])
        basis,k=orthonormal_union(mem.witness.basis,nuis);ready=float(np.mean(chem)) if chem else 0.;budget=metabolic_budget(ready);G,r=conditioned_map(rows,basis,mem.stable.n,ridge)
        if budget['rank']:d,s=truncated_delta(G,basis.T,ready,rank=min(rank,budget['rank']),cap=.4)
        else:d,s=Receiver.zero(mem.stable.n),dict(protected_rank=basis.shape[1],update_norm=0.,delta_rank=0,protected_error=0.)
        out.append(d);reports.append(dict(zone=z,readiness=ready,context_rank=k,**stats,**r,**s))
    return out,reports
