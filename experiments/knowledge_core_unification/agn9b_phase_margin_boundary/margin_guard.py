"""FIT-only context-margin guard on a bounded low-rank receptor.
Each linear inequality is derived from an actual past context-distinguishing
event and its measured local physical slope. We preserve a fraction of that
witnessed margin; no future innovation, oracle labels, or native threshold
writes. Linear certificate not a nonlinear physiological guarantee.
"""
import numpy as np
from receptor import Receiver,DIM,normal_residual
from eligibility import truncated_delta
from consolidation import matrix,metabolic_budget
from pair_local import acquire_local,observed

def constraints(pairs,z):
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context provenance')
    out=[]
    for i in range(0,len(pairs),2):
        a,b=[p['zones'].get(z) for p in pairs[i:i+2]]
        if a is None or b is None:continue
        for x,y in zip(a,b,strict=True):
            teacher,_,_=observed(x,y)
            for rec,t in ((x,teacher),(y,-teacher)):
                m=np.asarray(rec['margin'],float);s=np.asarray(rec['slope'],float);f=np.asarray(rec['feature'],float);Q=np.asarray(rec['basis'],float)
                g=float(rec['radius'])*np.sin(float(rec['angle']))
                ix=np.flatnonzero((t!=0)&(abs(s)*g>1e-12))
                if not len(ix):continue
                # Preserve one quarter of actual margin (not artificial threshold).
                v=np.sign(m[ix])*s[ix]*g;slack=.75*np.abs(m[ix])
                out.append((ix,v,slack,Q,f))
    return out

def changes(M,c):
    ix,v,slack,Q,f=c
    return v*normal_residual(M@f,Q)[ix]

def max_safe_scale(M,cs):
    scale=1.;violations=0
    for c in cs:
        d=changes(M,c);b=c[2];bad=d<(-b-1e-12);violations+=int(bad.sum())
        if np.any(bad):scale=min(scale,float(np.min(np.divide(b[bad],-d[bad]))))
    return max(0.,min(1.,scale)),violations

def project_guard(M,cs,protect,steps=12):
    p=np.asarray(protect,float).reshape(DIM,-1);V=np.array(M,float,copy=True);V-=V@p@p.T
    # Cyclic half-space projections; per-endpoint batch update, then exact
    # residual scale certificate after rank truncation. No claim of optimality.
    for _ in range(steps):
        any_bad=False
        for c in cs:
            ix,v,b,Q,f=c;f=f-p@(p.T@f);den_f=float(f@f)
            if den_f<=1e-15:continue
            d=changes(V,c);bad=d<(-b-1e-12)
            if not np.any(bad):continue
            any_bad=True
            for j in np.flatnonzero(bad):
                k=ix[j];e=np.zeros(V.shape[0]);e[k]=1.;e=normal_residual(e,Q);g=e*v[j]
                viol=-b[j]-changes(V,c)[j];den=float(g@g)*den_f
                if viol>1e-12 and den>1e-20:V+=np.outer(g,f)*(viol/den)
        if not any_bad:break
    return V

def acquire_margin_guard(pairs,memories,mode='project'):
    if mode not in ('project','scale','matched'):raise ValueError('mode')
    peer,ev=acquire_local(pairs,memories,rank=2,mode='peer')
    out=[];reports=[]
    for z,m in enumerate(memories):
        d=peer[z];ready=ev[z]['readiness'];cs=constraints(pairs,z);M=matrix(d)
        raw_scale,raw_bad=max_safe_scale(M,cs);project=project_guard(M,cs,m.witness.basis)
        cap=metabolic_budget(ready)
        if cap['rank'] and d.norm>1e-12:
            pd,_=truncated_delta(project,m.witness.basis.T,ready,rank=min(2,cap['rank']),cap=.4)
            pd=pd.scaled(min(1.,d.norm/max(pd.norm,1e-30)))
        else:pd=Receiver.zero(d.n)
        safe,post_bad=max_safe_scale(matrix(pd),cs);pd=pd.scaled(safe)
        if mode=='scale':chosen=d.scaled(raw_scale)
        elif mode=='project':chosen=pd
        else:chosen=d.scaled(min(1.,pd.norm/max(d.norm,1e-30)))
        final_scale,final_bad=max_safe_scale(matrix(chosen),cs)
        if mode!='matched' and final_bad:raise RuntimeError('linear context certificate failed')
        if chosen.norm>d.norm+1e-9:raise RuntimeError('trust cap')
        out.append(chosen);reports.append(dict(zone=z,readiness=ready,constraints=sum(len(c[0]) for c in cs),raw_violations=raw_bad,raw_scale=raw_scale,post_rank_violations=post_bad,project_scale=safe,final_violations=final_bad,final_scale=final_scale,raw_norm=d.norm,update_norm=chosen.norm,mode=mode))
    return out,reports
