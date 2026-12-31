"""Balanced physical phase subspaces using FIT-group-only normalized covariance.

The original phase projection maximizes absolute energy, dominated by high-dose
teacher rows. Here each observed source group has equal weight and each phase
has normalized total energy. A fixed finite minimax search uses FIT only;
the opposite phase always uses the exact complementary projector. No target
or token IDs are used. CAL is an independent refusal gate, never used to tune.
"""
import numpy as np
from .projection import BLOCKS
from .learned import metrics,require

def groups(rows,labels):
    x=np.asarray(rows,float)
    require(x.ndim==2 and len(x)==len(labels) and np.isfinite(x).all(),'actual physical group rows')
    ids=tuple(sorted(set(labels),key=repr));require(len(ids)>=2,'independent source groups')
    return tuple(x[np.array([g==v for g in labels],dtype=bool)]for v in ids)

def _energy_cov(rows):
    # Equal weight per source group, then normalize all phase energy, rather
    # than letting a long/noisy source define the learned physical read.
    n=sum(np.sum(x*x)>1e-20 for x in rows);require(n==len(rows),'nonzero groups')
    return sum((x.T@x/np.sum(x*x) for x in rows))/n

def _fit_score(A,B,ps):
    scores=[]
    from .learned import apply
    for phase,groups_ in ((True,A),(False,B)):
        for x in groups_:
            y=apply(x,ps,phase);scores.append(float(np.sum(y*y)/np.sum(x*x)))
    return min(scores),float(np.mean(scores))

def fit_balanced(onset,onset_groups,stop,stop_groups,*,blocks=BLOCKS):
    A=groups(onset,onset_groups);B=groups(stop,stop_groups);require(A[0].shape[1]==B[0].shape[1]==sum(blocks),'typed read dimension')
    ca,cb=_energy_cov(A),_energy_cov(B)
    best=None;trials=[]
    # Exactly fixed search space, FIT only. The tie break is conservative:
    # prefer balanced phase weighting and small diagonal regularization.
    for w in (.2,.35,.5,.65,.8):
        for shrink in (0.,.05,.2):
            ps=[];offset=0
            for d in blocks:
                a=ca[offset:offset+d,offset:offset+d];b=cb[offset:offset+d,offset:offset+d];offset+=d
                delta=w*a-(1-w)*b;D=(1-shrink)*delta+shrink*np.diag(np.diag(delta))
                _,U=np.linalg.eigh(D);Q=U[:,-d//2:];P=Q@Q.T
                require(np.max(abs(P@P-P))<1e-9 and abs(np.trace(P)-d/2)<1e-8,'same complementary rank')
                ps.append(P)
            ps=tuple(ps);mn,mean=_fit_score(A,B,ps);key=(mn,mean,-abs(w-.5),-shrink)
            trials.append(dict(weight=w,shrink=shrink,fit_min=mn,fit_mean=mean))
            if best is None or key>best[0]:best=(key,ps,w,shrink)
    return best[1],dict(weight=best[2],shrink=best[3],fit_min=best[0][0],fit_mean=best[0][1],trials=trials)

def evaluate(onset,og,stop,sg,cal_on,cal_og,cal_stop,cal_sg):
    from .learned import learn
    P,fit=fit_balanced(onset,og,stop,sg);Q=learn(onset,stop);A=groups(cal_on,cal_og);B=groups(cal_stop,cal_sg)
    def score(p):
        r=metrics(cal_on,cal_stop,p);r['group_min'],r['group_mean']=_fit_score(A,B,p);return r
    return P,dict(fit=fit,balanced=score(P),original=score(Q))

def audit(path):
    import json
    from hashlib import sha256
    rows=[];expected=[];idx=0
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r['kind']=='train_begin':
            idx=0;expected=[]
            for pair in r['pairs']:
                g=tuple(pair['stimulus']);expected.extend(((g,True),(g,False)))
        elif r['kind']=='teacher':
            require(idx<len(expected),'teacher receipt cardinality');g,phase=expected[idx];idx+=1;require(r['onset']==phase,'actual phase mismatch')
            if r['eventful']:rows.append(dict(group=g,phase=phase,read=r['read']))
        elif r['kind']=='train_end':require(idx==len(expected),'teacher scope mismatch')
    G=sorted({r['group']for r in rows},key=lambda g:sha256(str(g).encode()).hexdigest());cut=len(G)//2;fit=set(G[:cut]);cal=set(G[cut:])
    def arr(part,phase):
        r=[r for r in rows if r['group']in part and r['phase']is phase]
        return np.asarray([a['read']for a in r],float),[a['group']for a in r]
    return evaluate(*arr(fit,True),*arr(fit,False),*arr(cal,True),*arr(cal,False))

if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();_,r=audit(a.trace);r.update(scope='exposed_archive_exploratory_not_independent',native_ticks_added=0,live_write=False);a.out.write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k in ('balanced','original')})
