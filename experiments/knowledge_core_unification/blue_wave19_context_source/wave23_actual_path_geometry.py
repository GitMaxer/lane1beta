"""Detached ordered carrier test on exact observed native CA3 historical rows.
Source-state labels from observed witness only; no native output/HELD oracle
inside carrier. Distinct physical IDs across FIT/CAL/HELD. A single owner,
multiple split repetitions do not constitute independent physical seeds.
"""
import argparse,json,itertools
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np

def require(ok,msg):
    if not ok:raise ValueError(msg)
def unit(v):
    n=np.linalg.norm(v);require(n>1e-10,'nonzero vector');return v/n
def sha(x):return sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()
ANGLE=.22
UP=np.triu_indices(64,1)

def tangent(q,v):
    return unit(v-q*float(q@v))

def carrier(a,b,mode,R,P,Q):
    a=unit(a);b=unit(b);c=unit(a+b)
    if mode=='static':return c
    if mode=='weighted':d=a-b
    elif mode=='wedge':
        wedge=(np.outer(a,b)-np.outer(b,a))[UP]
        d=R@wedge
    elif mode=='role_block':d=P@a+Q@b
    elif mode=='symmetric_sham':d=R@((np.outer(a,b)+np.outer(b,a))[UP])
    else:raise ValueError('unknown candidate')
    d=tangent(c,d)
    f=np.cos(ANGLE)*c+np.sin(ANGLE)*d
    require(abs(np.linalg.norm(f)-1)<1e-10 and abs(float(f@c)-np.cos(ANGLE))<1e-10,'matched norm and angle')
    return f

def pairs(ids,classes):
    return [(i,j,classes[i],classes[j])for i,j in itertools.permutations(ids,2)if classes[i]!=classes[j]]
def encode_pairs(rows,table,mode,R,P,Q):
    return np.stack([carrier(table[i],table[j],mode,R,P,Q)for i,j,_,_ in rows])
def fit(X,Y,reg):
    q=np.concatenate([X,np.ones((len(X),1))],axis=1);A=q.T@q+reg*np.eye(q.shape[1])
    return np.linalg.solve(A,q.T@Y)
def score(X,W,labels,rows):
    z=np.concatenate([X,np.ones((len(X),1))],axis=1)@W
    out=np.stack([z[:,:4].argmax(1),z[:,4:].argmax(1)],axis=1)
    correct=np.all(out==labels,axis=1)
    by={(i,j):bool(c)for (i,j,_,_),c in zip(rows,correct,strict=True)}
    return dict(first=int((out[:,0]==labels[:,0]).sum()),second=int((out[:,1]==labels[:,1]).sum()),joint=int(correct.sum()),n=len(labels),both_reversed=sum(c and by[j,i]for (i,j),c in by.items()if i<j),reversed_n=len(labels)//2)

def audit(receipts,seed):
    data=json.loads(Path(receipts).read_text());B=data['repair_bank'];tab={int(k):np.asarray(v,float) for k,v in B['bank'].items()}
    class_=dict((int(i),int(w['state']))for i,w in B['witnesses'].items()if int(i)in tab)
    require(set(class_)==set(tab) and all(sha(tab[i])==B['witnesses'][str(i)]['pole_sha']for i in tab),'actual historical row SHA and source witness')
    rng=np.random.default_rng(seed);group={j:sorted(i for i,s in class_.items()if s==j)for j in range(4)}
    require(min(map(len,group.values()))>=5,'disjoint physical row support for each state')
    F,C,H=[],[],[]
    for v in group.values():
        idx=rng.permutation(v).tolist();F+=idx[:3];C+=idx[3:4];H+=idx[4:]
    require(len(set(F+C+H))==len(tab),'no overlapping physical rows')
    R=rng.normal(size=(64,len(UP[0])))/np.sqrt(64);P=np.linalg.qr(rng.normal(size=(64,64)))[0];Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    Fp,Cp,Hp=(pairs(ids,class_)for ids in (F,C,H))
    targets=lambda rows:np.array([[a,b]for _,_,a,b in rows])
    y=targets(Fp);yf=np.concatenate([np.eye(4)[y[:,0]],np.eye(4)[y[:,1]]],axis=1);cal,held=targets(Cp),targets(Hp)
    result=dict(seed=seed,native_owner=data['seed'],source_pin=data['source']['source_pins'][0],physical_splits=dict(fit=F,cal=C,held=H),arms={})
    for mode in ('static','weighted','wedge','role_block','symmetric_sham'):
        x,xc,xh=(encode_pairs(v,tab,mode,R,P,Q)for v in (Fp,Cp,Hp))
        candidates=[]
        for r in (.001,.01,.1,1.):
            W=fit(x,yf,r);s=score(xc,W,cal,Cp)
            candidates.append((s['joint'],s['first']+s['second'],-r,W))
        win=max(candidates,key=lambda v:v[:3]);s=score(xh,win[3],held,Hp)
        # Compare actual opposite-pair carrier bytes/numerical distance.
        ix={(i,j):z for (i,j,_,_),z in zip(Hp,xh,strict=True)}
        reverse=[float(np.linalg.norm(z-ix[j,i]))for(i,j),z in ix.items()if i<j]
        result['arms'][mode]=dict(s,reg=-win[2],cal_joint=win[0],reversal_distinct=sum(x>1e-8 for x in reverse),reversal_min=min(reverse))
    # Strong factorized source lookup on same disjoint row roster. Uses
    # access to BOTH original 64D rows (not equal 64D compressed budget).
    A=np.stack([unit(tab[i])for i in F]);Y=np.eye(4)[[class_[i]for i in F]]
    CA=np.stack([unit(tab[i])for i in C]);cy=np.asarray([class_[i]for i in C])
    cand=[]
    for r in(.001,.01,.1,1.):
        W=fit(A,Y,r);p=(np.concatenate([CA,np.ones((len(C),1))],1)@W).argmax(1);cand.append((int((p==cy).sum()),-r,W))
    win=max(cand,key=lambda q:q[:2]);HA=np.stack([unit(tab[i])for i in H]);pp=(np.concatenate([HA,np.ones((len(H),1))],1)@win[2]).argmax(1);pred=dict(zip(H,map(int,pp),strict=True))
    result['factorized_control']=dict(single_n=len(H),single_correct=sum(pred[i]==class_[i]for i in H),joint=sum(pred[i]==a and pred[j]==b for i,j,a,b in Hp),n=len(Hp),reg=-win[1])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[11901,11903,11909,11911,11917,11923,11927,11929]);a=p.parse_args()
    rows=[audit(a.receipts,s)for s in a.seeds];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False))
