"""Detached relative role sign binding for already observed native cue vectors."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from native_flat_scope import require
def mask(offset,d=64,seed=17201):
    require(type(offset)is int and 0<=offset<16 and type(d)is int and 0<d<=65536,'bounded relative temporal role')
    if offset==0:return torch.ones(d,dtype=torch.float32)
    h=hashlib.sha256(b'lane.orange.temporal.role.v1\0'+str(seed).encode()+b'\0'+str(offset).encode()).digest()
    rng=np.random.default_rng(int.from_bytes(h[:8],'big'));a=np.ones(d,dtype=np.float32);a[:d//2]=-1.;rng.shuffle(a);return torch.from_numpy(a)
def bind(x,offset,seed=17201):
    require(type(x)is torch.Tensor and x.shape==(64,)and x.dtype==torch.float32 and bool(torch.isfinite(x).all()),'actual finite native cue code')
    return x*mask(offset,64,seed).to(x)
def cue(rows,encoder,seed=17201):
    """rows=(relative offset, actual native-supported token ID, positive raw score)."""
    require(type(rows)is tuple and 0<len(rows)<=4096,'bounded actual temporal rows')
    keys=set();vectors=[];values=[]
    for o,t,s in rows:
        require(type(o)is int and 0<=o<16 and type(t)is int and 0<=t<=50256 and (o,t)not in keys and isinstance(s,(int,float))and not isinstance(s,bool)and np.isfinite(s)and s>0,'unique actual native temporal evidence')
        keys.add((o,t));v=F.normalize(encoder(t).detach().float().flatten(),p=2,dim=0);require(v.shape==(64,)and v.norm()>0,'actual native nonzero cue vector')
        vectors.append(bind(v,o,seed));values.append(s)
    require(vectors,'nonempty actual temporal role evidence')
    w=torch.softmax(torch.tensor(values,dtype=torch.float32),dim=0);return F.normalize(torch.stack(vectors).T@w,p=2,dim=0)
