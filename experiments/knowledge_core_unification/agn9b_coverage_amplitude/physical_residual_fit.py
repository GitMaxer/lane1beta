"""Fit a shared receptor to *actual* past local margin deficits.
Unlike summing gradients, minimizes a weighted physical linearization error
per endpoint after its own chart projection and measured activation slope.
Only witnessed sibling role events define desired directions. No labels,
future innovation, or native threshold changes. Independent native gate is
still authoritative; linearized residual loss is not acquisition.
"""
import numpy as np
from receptor import Receiver,DIM,normal_residual
from consolidation import metabolic_budget,matrix
from eligibility import truncated_delta
from pair_local import observed

def examples(pairs,z):
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context provenance')
    xs=[]
    for i in range(0,len(pairs),2):
        a,b=[p['zones'].get(z) for p in pairs[i:i+2]]
        if a is None or b is None:continue
        obs=[observed(*v) for v in (a,b)]
        for j,ends in enumerate((a,b)):
            t,spread,_=obs[j];peer,ps,_=obs[1-j];t=np.where(t*peer<0,0.,np.where(t==0,.5*peer,.5*t));spread=np.maximum(spread,ps)
            for rec,teacher in zip(ends,(t,-t),strict=True):
                m=np.asarray(rec['margin'],float);s=np.asarray(rec['slope'],float);sd=np.asarray(rec['sd'],float);op=np.asarray(rec['open'],bool);f=np.asarray(rec['feature'],float);Q=np.asarray(rec['basis'],float)
                g=float(rec['radius'])*np.sin(float(rec['angle']));chem=float(rec['chemistry']);s=s*g
                width=np.sqrt(sd**2+(.55*abs(s))**2+spread**2+.025**2)
                mask=(teacher!=0)&op&(abs(s)>1e-10)&(abs(m)<=3*width)&(chem>0)
                if not np.any(mask):continue
                # Desired bounded margin correction, never a new artificial spike.
                target=np.sign(teacher)*np.minimum(np.maximum(.25*width-np.sign(teacher)*m,0.),.55*abs(s))*mask
                weight=np.sqrt(abs(teacher)*chem*np.exp(-.5*(m/width)**2))*mask
                xs.append((f,Q,s,weight,target))
    return xs

def loss_gradient(M,rows,ridge=.001):
    G=ridge*M;loss=.5*ridge*float(np.sum(M*M))
    for f,Q,s,w,t in rows:
        err=w*(s*normal_residual(M@f,Q)-t);loss+=.5*float(err@err)
        G+=np.outer(normal_residual(err*w*s,Q),f)
    return loss,G

def fit(rows,protect,n,ready,mode='fit',iterations=80):
    if mode not in ('fit','gradient'):raise ValueError('mode')
    p=np.asarray(protect,float).reshape(DIM,-1);V=np.zeros((n,DIM));cap=metabolic_budget(ready)
    initial,G=loss_gradient(V,rows)
    if not rows or not cap['rank'] or np.linalg.norm(G)<1e-12:return Receiver.zero(n),dict(initial_loss=initial,fit_loss=initial,rank_loss=initial,update_norm=0.,steps=0)
    # Lipschitz bound of sum of endpoint linear maps + ridge.
    L=.001+sum(float(np.max((s*w)**2))*float(f@f) for f,Q,s,w,t in rows)
    # Both arms have the same chemical norm cap. Fit is optimized in the
    # sealed complement; rank truncation followed by best scalar backoff.
    trust=.4*min(1.,ready/.25)
    for k in range(iterations if mode=='fit' else 1):
        loss,G=loss_gradient(V,rows);G-=G@p@p.T;V-=G/L;V*=min(1.,trust/max(float(np.linalg.norm(V)),1e-30))
    fl,_=loss_gradient(V,rows)
    d,_=truncated_delta(V,p.T,ready,rank=min(2,cap['rank']),cap=.4)
    if mode=='fit':
        d=d.scaled(min(1.,np.linalg.norm(V)/max(d.norm,1e-30)))
    # Exact optimum along compressed direction under quadratic local proxy.
    M=matrix(d);l0,g0=loss_gradient(np.zeros_like(V),rows);l1,g1=loss_gradient(M,rows);den=float(np.sum((g1-g0)*M));a=float(np.clip(-np.sum(g0*M)/max(den,1e-30),0.,1.))
    d=d.scaled(a);rl,_=loss_gradient(matrix(d),rows)
    return d,dict(initial_loss=initial,fit_loss=fl,rank_loss=rl,update_norm=d.norm,steps=k+1)

def acquire_residual_fit(pairs,memories,mode='fit'):
    out=[];reports=[]
    for z,m in enumerate(memories):
        r=examples(pairs,z);ready=float(np.mean([x['chemistry'] for v in pairs for x in v['zones'].get(z,())])) if r else 0.
        d,info=fit(r,m.witness.basis,m.stable.n,ready,mode)
        out.append(d);reports.append(dict(zone=z,readiness=ready,examples=len(r),active_cells=sum(int(np.count_nonzero(x[3])) for x in r),mode=mode,**info))
    return out,reports
