"""Cross-zone *physical-coordinate* low-rank credit transfer.
Shared 64D contact-coordinate operator learned only from observed FIT local
margin/slope/role evidence. Native fixed feedforward weights transport its
action into the current zone; no change to W, routing, HKB, SLL or state.
Unseen zones receive a diagnostic candidate, never admitted from extrapolation.
"""
import numpy as np
from receptor import Receiver,DIM,normal_residual
from consolidation import matrix,metabolic_budget
from eligibility import truncated_delta
from physical_residual_fit import examples

def carrier(ff):
    f=np.asarray(ff,float)
    if f.ndim!=2 or f.shape[1]!=64 or not np.isfinite(f).all():raise ValueError('native carrier ABI')
    # Spectral normalization lets the same latent trust bound apply per zone.
    return f/max(float(np.linalg.norm(f,ord=2)),1e-30)

def loss_grad(K,rows,ridge=.001):
    loss=.5*ridge*float(np.sum(K*K));G=ridge*K
    for B,f,Q,s,w,t in rows:
        err=w*(s*normal_residual(B@(K@f),Q)-t);loss+=.5*float(err@err)
        G+=np.outer(B.T@normal_residual(err*w*s,Q),f)
    return loss,G

def fit_shared(rows,ready,steps=80):
    K=np.zeros((64,DIM));initial,G=loss_grad(K,rows);b=metabolic_budget(ready)
    if not rows or not b['rank'] or np.linalg.norm(G)<1e-12:return Receiver.zero(64),dict(initial_loss=initial,fit_loss=initial,rank_loss=initial)
    L=.001+sum(float(np.max((s*w)**2))*float(f@f) for B,f,Q,s,w,t in rows)
    cap=.4*min(1.,ready/.25)
    for _ in range(steps):
        l,G=loss_grad(K,rows);K-=G/L;K*=min(1.,cap/max(np.linalg.norm(K),1e-30))
    fl,_=loss_grad(K,rows);d,_=truncated_delta(K,[],ready,rank=min(2,b['rank']),cap=.4);d=d.scaled(min(1.,np.linalg.norm(K)/max(d.norm,1e-30)))
    D=matrix(d);l0,g0=loss_grad(np.zeros_like(D),rows);l1,g1=loss_grad(D,rows);den=float(np.sum((g1-g0)*D));a=float(np.clip(-np.sum(g0*D)/max(den,1e-30),0.,1.));d=d.scaled(a)
    rl,_=loss_grad(matrix(d),rows);return d,dict(initial_loss=initial,fit_loss=fl,rank_loss=rl)

def transport(d,B):
    return Receiver(B@d.left,d.right)

def match_global(*maps):
    norms=[float(np.sqrt(sum(x.norm**2 for x in v))) for v in maps];cap=min(norms)
    return [[x.scaled(min(1.,cap/max(n,1e-30))) for x in v] for v,n in zip(maps,norms,strict=True)],norms,cap

def acquire_shared(pairs,ff,seed):
    B=[carrier(x) for x in ff];rows=[];counts=[];chem=[]
    for z,b in enumerate(B):
        r=examples(pairs,z);rows.extend((b,*x) for x in r);counts.append(len(r))
        if r:chem.extend(x['chemistry'] for v in pairs for x in v['zones'].get(z,()))
    ready=float(np.mean(chem)) if chem else 0.;d,info=fit_shared(rows,ready)
    sham=Receiver(d.left[np.random.default_rng(seed).permutation(64)],d.right)
    full=[transport(d,b) for b in B];sh=[transport(sham,b) for b in B];seen=[x if c else Receiver.zero(x.n) for x,c in zip(full,counts,strict=True)]
    return dict(shared=full,shared_seen=seen,shared_sham=sh),dict(rows=len(rows),zone_examples=counts,readiness=ready,rank=d.rank,latent_bytes=d.nbytes,latent_norm=d.norm,derived_norms=[x.norm for x in full],**info)
