"""M66 compositional BPE token geometry trained only from measured physical
pairs. Local corpus vocabulary, sparse token/position/bigram/subtoken
features compressed to a 64D learned physical coordinate system.
"""
from collections import Counter
import numpy as np
from .local_dendritic_intervention import unit
def features(ids,id_to_piece,mode):
    ids=tuple(map(int,ids));r=Counter()
    for i,t in enumerate(ids):
        r[('token',t)]+=1.
        if mode=='composed':
            r[('pos',min(3,4*i//max(1,len(ids))),t)]+=.5
            if i:r[('pair',ids[i-1],t)]+=.5
            piece=id_to_piece[t].replace('Ġ','').lower()
            # Observable token orthography, not a linguistic label.
            if piece.isalpha():
                p='^'+piece+'$'
                for j in range(len(p)-2):r[('char',p[j:j+3])]+=.25
    return r
def vocabulary(rows):
    # At least two observed FIT sources for each feature.
    count=Counter(k for r in rows for k in r)
    return {k:i for i,k in enumerate(sorted((k for k,n in count.items() if n>=2),key=str))}
def matrix(rows,vocab):
    x=np.zeros((len(rows),len(vocab)),float)
    for i,r in enumerate(rows):
        for k,v in r.items():
            if k in vocab:x[i,vocab[k]]=v
    return np.stack([unit(v) for v in x])
def fit(x,y,ridge):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<8 or not np.isfinite(x).all() or not np.isfinite(y).all() or ridge<=0:raise ValueError('paired numeric FIT')
    # 64 physical axes from measured FIT only; no class label matrix.
    target=np.stack([unit(v) for v in y]);mu=target.mean(0);_,_,vt=np.linalg.svd(target-mu,full_matrices=False);basis=vt[:64].T
    z=(target-mu)@basis;z=np.pad(z,((0,0),(0,64-z.shape[1])))
    xc=x-x.mean(0);coef=xc.T@np.linalg.solve(xc@xc.T+ridge*np.eye(len(xc)),z)
    return x.mean(0),coef
def embed(x,mu,coef):
    v=(np.asarray(x,float)-mu)@coef
    return np.stack([unit(r) for r in v])
