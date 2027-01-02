"""AGN-9B: bounded credit from actual same-state role-swapped event pairs.
Pair evidence is observed, not a future spike or a token target. The two
endpoints must have physically consistent emitted events and open gates.
A sibling context can transfer a *witnessed* role contrast on the same
phase; conflicting local/context evidence abstains. No native writes.
"""
from __future__ import annotations
import numpy as np
from receptor import Receiver,DIM,normal_residual
from eligibility import truncated_delta,permute_delta
from consolidation import metabolic_budget

def observed(a,b):
    ma,mb=(np.asarray(x['margin'],float) for x in (a,b));sa,sb=(np.asarray(x['spikes'])!=0 for x in (a,b))
    oa,ob=(np.asarray(x['open'],bool) for x in (a,b));la,lb=(np.asarray(x['slope'],float) for x in (a,b))
    n=len(ma)
    if any(v.shape!=(n,) for v in (mb,sa,sb,oa,ob,la,lb)) or not all(np.isfinite(v).all() for v in (ma,mb,la,lb)):
        raise ValueError('paired endpoint ABI')
    diff=sa.astype(float)-sb.astype(float)
    # Margin signs must predict the emitted events where both gates were open.
    consistent=(diff*(ma-mb)>0)&((ma>=0)==sa)&((mb>=0)==sb)
    opened=oa&ob; reachable=(abs(la)+abs(lb)>1e-10)
    good=(diff!=0)&consistent&opened&reachable
    return diff*good, abs(ma-mb),dict(observed=int(np.count_nonzero(diff)),consistent=int(np.count_nonzero((diff!=0)&consistent)),opened=int(np.count_nonzero((diff!=0)&consistent&opened)),nonzero_slope=int(np.count_nonzero(good)))

def local_endpoint(rec,teacher,spread):
    t=np.asarray(teacher,float);m=np.asarray(rec['margin'],float);s=np.asarray(rec['slope'],float);sd=np.asarray(rec['sd'],float);o=np.asarray(rec['open'],bool);f=np.asarray(rec['feature'],float)
    g=float(rec['radius'])*np.sin(float(rec['angle']));chem=float(rec['chemistry'])
    if not(t.shape==m.shape==s.shape==sd.shape==o.shape==spread.shape) or f.shape!=(DIM,) or not np.isfinite(np.concatenate([t,m,s,sd,spread,f])).all() or np.any(abs(t)>1) or not 0<=chem<=1 or not g>=0:
        raise ValueError('causal endpoint ABI')
    # Width responds to observed physical paired margin spread, actual OU
    # SD and reachable tangent. Do not select arbitrarily distant cells.
    width=np.sqrt(sd**2+(.55*abs(s)*g)**2+spread**2+.025**2)
    qualified=(abs(t)>0)&o&(abs(s)>1e-10)&(abs(m)<=3*width)&(g>1e-12)
    residual=np.clip((.25*width-np.sign(t)*m)/width,0.,1.)
    raw=t*s*g*residual*np.exp(-.5*(m/width)**2)*qualified*chem
    return np.outer(normal_residual(raw,rec['basis']),f),dict(events=int(np.count_nonzero(t)),reachable=int(np.count_nonzero(qualified)),chemical=int(np.count_nonzero(qualified&(chem>0))),nonzero=int(np.count_nonzero(abs(raw)>1e-10)))

def acquire_local(pairs,memories,rank=2,mode='peer'):
    if mode not in ('local','peer') or rank not in (1,2):raise ValueError('credit policy')
    # AGN8 panel emits exactly two consecutive context pairs per group/phase.
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context paired provenance')
    out=[];reports=[]
    for z,mem in enumerate(memories):
        n=mem.stable.n;G=np.zeros((n,DIM));chem=[];stats={k:0 for k in ('observed','consistent','opened','nonzero_slope','events','reachable','chemical','nonzero','conflict','peer_only')}
        for i in range(0,len(pairs),2):
            pp=pairs[i:i+2];ev=[]
            for p in pp:
                if z not in p['zones']:ev.append(None);continue
                a,b=p['zones'][z];t,spread,r=observed(a,b);ev.append((t,spread,(a,b)))
                for k,v in r.items():stats[k]+=v
            for j,e in enumerate(ev):
                if e is None:continue
                t,spread,ends=e;peer=ev[1-j]
                # Local observed witness is conservative. If other context
                # evidences a real otherwise absent contrast, use half credit.
                t=t*.5
                if peer is not None:
                    pt,ps,_=peer;conflict=(t*pt<0);stats['conflict']+=int(conflict.sum())
                    if mode=='peer':
                        stats['peer_only']+=int(np.count_nonzero((t==0)&(pt!=0)))
                        t=np.where(t==0,.5*pt,t);spread=np.maximum(spread,ps)
                    t=np.where(conflict,0.,t)
                for r,sign in zip(ends,(1.,-1.),strict=True):
                    g,c=local_endpoint(r,sign*t,spread)
                    for k,v in c.items():stats[k]+=v
                    if c['nonzero']:G+=g;chem.append(r['chemistry'])
        readiness=float(np.mean(chem)) if chem else 0.
        cap=metabolic_budget(readiness)
        if cap['rank']:
            d,s=truncated_delta(G,mem.witness.basis.T,readiness,rank=min(rank,cap['rank']),cap=.4)
        else:d,s=Receiver.zero(n),dict(protected_rank=mem.witness.rank,update_norm=0.,delta_rank=0,protected_error=0.)
        out.append(d);reports.append(dict(zone=z,readiness=readiness,gradient_norm=float(np.linalg.norm(G)),**stats,**s))
    return out,reports
