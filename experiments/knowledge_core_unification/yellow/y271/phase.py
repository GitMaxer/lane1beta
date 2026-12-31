"""Exploratory analysis of exactly witnessed native Mesh frames; no native hooks."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode,verify


def observe(r,window,rule):
    """Return vector and actual tick index; silent windows explicitly refused."""
    a=decode(r['vectors']);w=np.asarray(r['winners'])
    i=4*window;j=i+4
    indices=np.flatnonzero(w[i:j]>0)+i
    if len(indices)==0:return None,None
    if rule not in ('first','last'):raise ValueError('fixed event rule')
    k=int(indices[0] if rule=='first' else indices[-1])
    return a[k].astype(float),k+1


def qualify(rows,rule):
    from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,Pair,learn_theta
    def pairs(split,role,tag,gain=None):
        out=[]
        for r in rows:
            if r['split']!=split or (gain is not None and r['gains'][1]!=gain):continue
            x,_=observe(r,0,rule);y,_=observe(r,1,rule)
            if x is None or y is None:continue
            who=r['source'];out.append(Pair('basis' if split=='basis' else 'ctx',role,tag+':group:'+who,tag+':source:'+who,0,x,y))
        return out
    basis=pairs('basis','basis','basis')
    try:t=learn_theta(256,4,tuple(basis))
    except ValueError as ex:return dict(status='basis_refused',reason=str(ex))
    m=Memory(t);result=[]
    for i,g in enumerate((.35,.55,.75)):
        k=f'g{i}';f=pairs('fit',k,'fit:'+k,g);v=pairs('val',k,'val:'+k,g)
        accepted=sum(m.acquire(r) is not None for r in f)
        A=np.stack([r.x for r in f])@t.basis if f else np.zeros((0,4))
        eig=np.linalg.eigvalsh(A.T@A)
        c=m.certify('ctx',k,tuple(v))
        result.append(dict(gain=g,fit_n=len(f),accepted=accepted,val_n=len(v),gram_eigenvalues=eig.tolist(),
                           gram_ratio=float(eig[0]/max(eig[-1],1e-30)),
                           certificate=None if c is None else dict(passed=c.passed,fit=float(c.fit_relative),val=float(c.validation_relative),worst=float(c.worst_relative))))
    return dict(status='all_anchor_qualified' if all(r['certificate'] and r['certificate']['passed'] for r in result) else 'anchor_refused',roles=result)


def census(c):
    native=verify(c);rows=c['capture']['rows'];ref={r['source']:r for r in rows}
    phase=[]
    for i,rs in enumerate((list(ref.values()),rows,[r for r in rows if r['split']=='held'])):
        a=np.array([r['winners'][4*i:4*i+4] for r in rs])
        phase.append(dict(window=i,n=len(rs),positive_counts=np.sum(a>0,axis=0).tolist(),
                          event_counts={str(k):int(np.count_nonzero(np.sum(a>0,axis=1)==k)) for k in range(5)}))
    rules=[]
    for rule in ('first','last'):
        bysplit={}
        for split in ('basis','fit','val','gaincal','held'):
            rs=[r for r in rows if r['split']==split]
            xx={};pairs=[]
            for r in rs:
                x,i=observe(r,0,rule);y,j=observe(r,1,rule)
                if x is None or y is None:continue
                xx[r['source']]=x;pairs.append((x,y,i,j))
            if not xx:
                bysplit[split]=dict(n=len(rs),admitted=0);continue
            X=np.stack(list(xx.values()))
            D=np.stack([y-x for x,y,_,_ in pairs])
            sv=np.linalg.svd(X-X.mean(axis=0),compute_uv=False)
            dr=np.linalg.svd(D,compute_uv=False)
            bysplit[split]=dict(n=len(rs),admitted=len(pairs),unique_sources=len({v.tobytes() for v in X}),
                centered_relative_spectrum=(sv/max(sv[0],1e-30)).tolist(),residual_relative_spectrum=(dr/max(dr[0],1e-30)).tolist(),
                ref_event_ticks=sorted({i for _,_,i,_ in pairs}),target_event_ticks=sorted({j for _,_,_,j in pairs}))
        rules.append(dict(rule=rule,splits=bysplit,stock=qualify(rows,rule)))
    return dict(seed=native['seed'],physical_ticks=native['physical_ticks'],phase=phase,rules=rules)


def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[census(json.loads(p.read_text())) for p in a.paths]
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
