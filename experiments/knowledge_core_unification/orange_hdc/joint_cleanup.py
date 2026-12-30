"""Research-only MAP superposition cleanup from known keys, unknown values."""
from __future__ import annotations
import numpy as np

def require(cond,msg):
    if not cond:raise ValueError(msg)

def check_codes(keys,codebook,bundle):
    require(type(keys) is np.ndarray and type(codebook) is np.ndarray and type(bundle) is np.ndarray,'native numpy operands')
    require(keys.ndim==2 and codebook.ndim==2 and bundle.ndim==1 and keys.shape[1]==codebook.shape[1]==len(bundle) and len(keys)>0 and len(codebook)>1,'shape')
    require(keys.dtype==np.int8 and codebook.dtype==np.int8 and bundle.dtype==np.int32,'exact integer domains')
    require(np.all((keys==1)|(keys==-1))and np.all((codebook==1)|(codebook==-1)),'bipolar words')
    require(len({k.tobytes()for k in keys})==len(keys),'duplicate composite keys')
    require(len({v.tobytes()for v in codebook})==len(codebook),'duplicate item codes')
    # FP32 dot summation is exact integer under this conservative absolute bound.
    require(int(np.abs(bundle.astype(np.int64)).max()+len(keys))*len(bundle)<2**23,'unsafe exact score bound')

def direct(keys,codebook,bundle):
    check_codes(keys,codebook,bundle)
    y=(keys.astype(np.float32)*bundle.astype(np.float32))@codebook.astype(np.float32).T
    return y.argmax(1).astype(np.int64)

def energy(r):
    a=r.astype(np.int64);return int(a@a)

def decode(keys,codebook,bundle,max_sweeps=6):
    require(type(max_sweeps)is int and 0<=max_sweeps<=64,'sweep bound')
    guess=direct(keys,codebook,bundle);initial=guess.copy()
    residual=bundle.copy()-(keys*codebook[guess]).sum(axis=0,dtype=np.int32)
    E=energy(residual);start=E;book=codebook.astype(np.float32);hist=[]
    for sweep in range(max_sweeps):
        changed=0;edrop=0
        for i,k in enumerate(keys):
            old=int(guess[i]);r=residual+k*codebook[old]
            scores=book@(r.astype(np.float32)*k.astype(np.float32))
            best=int(scores.argmax());gain=int(scores[best])-int(scores[old])
            if gain>0:
                residual=r-k*codebook[best];guess[i]=best;E-=2*gain;edrop+=2*gain;changed+=1
                require(E>=0,'energy underflow')
        require(E==energy(residual),'exact residual energy identity')
        hist.append(dict(sweep=sweep+1,changed=changed,energy=E,drop=edrop))
        if not changed:break
    require(np.array_equal(residual,bundle-(keys*codebook[guess]).sum(axis=0,dtype=np.int32)),'residual reconstruction')
    return dict(initial=initial,decoded=guess,initial_energy=start,final_energy=E,sweeps=hist)

def bundle(keys,codebook,values,noise=None):
    require(type(values)is np.ndarray and values.dtype==np.int64 and values.shape==(len(keys),) and np.all(values>=0) and np.all(values<len(codebook)),'exact value inventory')
    v=(keys*codebook[values]).sum(axis=0,dtype=np.int32)
    if noise is not None:
        require(type(noise)is np.ndarray and noise.dtype==np.int32 and noise.shape==v.shape,'noise shape');v=v+noise
    check_codes(keys,codebook,v);return v
