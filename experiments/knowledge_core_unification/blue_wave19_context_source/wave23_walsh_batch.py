"""Vectorized separable antisymmetric path transport and an immutable
source/physical-owner pinned projection bank. A caller must separately own
an already source-qualified physical row bank; this cache grants no semantic
or execution authority. No decoder or neuron writes.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from .authority import issue,issued
from .wave23_actual_path_geometry import require,sha,UP
from .wave23_walsh_path import parameters

def unit(x):
    v=np.asarray(x,float);n=np.linalg.norm(v,axis=-1,keepdims=True)
    require(v.shape[-1]==64 and np.isfinite(v).all() and np.all(n>1e-10),'finite nonzero 64D operand')
    return v/n

def fwht_batch(x):
    v=np.asarray(x,float).copy();shape=v.shape;require(shape[-1]==64,'64D Walsh')
    v=v.reshape(-1,64);s=1
    while s<64:
        w=v.reshape(len(v),-1,2*s);a=w[...,:s].copy();b=w[...,s:].copy()
        w[...,:s]=a+b;w[...,s:]=a-b;s*=2
    return (v/8.).reshape(shape)

def project(x,params):
    ix,s,jx,t=params
    return fwht_batch(x[...,ix]*s),fwht_batch(x[...,jx]*t)

def combine(a,b,d,angle):
    require(type(angle)is float and 0.<angle<np.pi/2,'explicit bounded angle')
    c=unit(a+b);v=d-c*np.sum(c*d,axis=-1,keepdims=True);z=np.cos(angle)*c+np.sin(angle)*unit(v)
    require(np.max(np.abs(np.linalg.norm(z,axis=-1)-1))<1e-10 and np.max(np.abs(np.sum(c*z,axis=-1)-np.cos(angle)))<1e-10,'matched actual path energy and angle')
    return z

def direct(a,b,params,angle=.22):
    a=unit(a);b=unit(b);L1,R1=project(a,params);L2,R2=project(b,params)
    return combine(a,b,L1*R2-L2*R1,angle)

@dataclass(frozen=True)
class PathProjectionBank:
    sid:str
    physical_owner:str
    seed:int
    rows:tuple
    def digest(self):return sha256(json.dumps(vars(self),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def compile_bank(rows,*,source_pin,physical_owner,seed):
    require(type(source_pin)is str and len(source_pin)==64 and type(physical_owner)is str and len(physical_owner)==64 and type(seed)is int,'explicit owned source and physical anchor')
    require(type(rows)is tuple and 1<=len(rows)<=4096,'bounded verified actual row roster')
    ids=[r[0]for r in rows];require(len(set(ids))==len(ids),'unique physical row IDs')
    p=parameters(seed)[3][0];out=[]
    for i,expected,v in sorted(rows):
        require(type(i)is int and i>=0 and sha(v)==expected,'exact admitted physical row SHA')
        x=unit(v);L,R=project(x,p)
        out.append((i,expected,tuple(map(float,x)),tuple(map(float,L)),tuple(map(float,R))))
    return issue(PathProjectionBank(source_pin,physical_owner,seed,tuple(out)))

def cached(B,pairs,*,source_pin,physical_owner,angle=.22):
    require(type(B)is PathProjectionBank and issued(B) and (B.sid,B.physical_owner)==(source_pin,physical_owner),'current immutable physical/source projection bank')
    require(type(pairs)is tuple and 1<=len(pairs)<=65536 and all(type(i)is int and type(j)is int and i!=j for i,j in pairs),'bounded ordered distinct physical operands')
    r={a[0]:a for a in B.rows}
    require(all(i in r and j in r for i,j in pairs),'known certified physical operands')
    a=np.asarray([r[i][2]for i,j in pairs]);b=np.asarray([r[j][2]for i,j in pairs])
    L1=np.asarray([r[i][3]for i,j in pairs]);R1=np.asarray([r[i][4]for i,j in pairs])
    L2=np.asarray([r[j][3]for i,j in pairs]);R2=np.asarray([r[j][4]for i,j in pairs])
    return combine(a,b,L1*R2-L2*R1,angle)

def dense_batch(a,b,R,angle=.22):
    a=unit(a);b=unit(b);i,j=UP
    d=(a[:,i]*b[:,j]-a[:,j]*b[:,i])@R.T
    return combine(a,b,d,angle)
