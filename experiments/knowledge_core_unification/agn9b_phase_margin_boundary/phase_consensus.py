"""Conservative phase-consensus credit; FIT-only.
Minimum-norm convex hull gives common-ascent direction when attainable.
This is a certificate on empirical low-rank credit directions, NOT a proof
of downstream spikes. Post-rank compression certificate is rechecked.
"""
import numpy as np
from receptor import Receiver,DIM
from eligibility import truncated_delta
from consolidation import metabolic_budget,matrix
from pair_local import acquire_local

def simplex_minimum(gram,steps=128):
    g=np.asarray(gram,float)
    if g.ndim!=2 or g.shape[0]!=g.shape[1] or not len(g) or not np.isfinite(g).all() or not np.allclose(g,g.T):raise ValueError('Gram ABI')
    a=np.full(len(g),1/len(g))
    for _ in range(steps):
        ga=g@a;j=int(np.argmin(ga));v=-a.copy();v[j]+=1
        den=float(v@g@v)
        if den<=1e-14:break
        t=np.clip(-float(v@ga)/den,0.,1.)
        if t<1e-10:break
        a+=t*v
    return a

def consensus(directions,protect,ready,mode='maximin'):
    arr=np.asarray(directions,float)
    if arr.ndim!=3 or arr.shape[-1]!=DIM or not np.isfinite(arr).all():raise ValueError('direction ABI')
    n=arr.shape[1];p=np.asarray(protect,float).reshape(DIM,-1);q=arr-(arr@p)@p.T
    norms=np.linalg.norm(q.reshape(len(q),-1),axis=1)
    q=q[norms>1e-12];bud=metabolic_budget(ready)
    info=dict(nonzero_phases=len(q),mode=mode,minimum_alignment=0.,uncompressed_minimum=0.,abstained=True)
    if len(q)<2 or not bud['rank']:return Receiver.zero(n),info
    q/=np.linalg.norm(q.reshape(len(q),-1),axis=1)[:,None,None]
    v=q.reshape(len(q),-1);weights=simplex_minimum(v@v.T) if mode=='maximin' else np.full(len(q),1/len(q))
    if mode not in ('maximin','average'):raise ValueError('consensus mode')
    g=np.einsum('i,ijk->jk',weights,q);ng=np.linalg.norm(g);info['uncompressed_minimum']=float(np.min(v@g.ravel()/max(ng,1e-30)))
    if ng<=1e-12:return Receiver.zero(n),info
    delta,_=truncated_delta(g,p.T,ready,rank=min(2,bud['rank']),cap=.4)
    dm=matrix(delta);align=v@dm.ravel()/max(np.linalg.norm(dm),1e-30);info['minimum_alignment']=float(align.min())
    # No update with contradictory observed phases. Average is matched
    # comparator without this guard, not a secretly stronger qualification.
    if mode=='maximin' and info['minimum_alignment']<=1e-8:return Receiver.zero(n),info
    info['abstained']=delta.norm<=1e-12
    return delta,info

def acquire_consensus(pairs,memories,mode='maximin'):
    phases=sorted({x['phase'] for x in pairs}); ds=[]
    for phase in phases:
        d,e=acquire_local([x for x in pairs if x['phase']==phase],memories,rank=2,mode='peer')
        ds.append((d,e))
    out=[];reports=[]
    for z,m in enumerate(memories):
        dirs=np.stack([matrix(d[z]) for d,e in ds]);rr=[e[z]['readiness'] for d,e in ds if d[z].norm>1e-12]
        ready=float(np.mean(rr)) if rr else 0.
        d,info=consensus(dirs,m.witness.basis,ready,mode)
        out.append(d);reports.append(dict(zone=z,readiness=ready,phases=len(phases),gradient_norm=float(np.linalg.norm(dirs)),**info))
    return out,reports
