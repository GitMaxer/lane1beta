"""Detached nonlinear per-anchor orthogonal-frame extension of actual Q8.

Existing axis 0..7 bytes unchanged. Extra axes depend on the exact stable
source anchor and identity key, not a universally fixed linear isometry.
No native authority, context parser, or row migration.
"""
import hashlib,json
import numpy as np
from octonion_extension import action
VERSION="q8-conditional-frame-v1"

def require(v,m):
    if not v:raise ValueError(m)

def key_bytes(stable_key):
    require(type(stable_key)in (tuple,list)and len(stable_key)==4 and all(type(x)is str and 0<len(x)<=1024 for x in stable_key),"bounded stable source key")
    return json.dumps(list(stable_key),separators=(",",":"),ensure_ascii=False).encode()

def residual(v,Q):
    # Twice-reorthogonalized modified projection, Float64.
    u=v.copy()
    for _ in range(2):u-=Q.T@(Q@u)
    return u

def frame(anchor,stable_key,count=24,pivots=None):
    require(type(anchor)is np.ndarray and anchor.dtype==np.float32 and anchor.shape==(64,)and np.isfinite(anchor).all(),"actual finite 64D anchor")
    require(type(count)is int and 8<=count<=24,"conditional 24D role support bound")
    nz=np.flatnonzero(anchor);require(np.array_equal(nz,np.arange(24)),"explicit observed giver support (24 contiguous coordinates)")
    norm=float(np.linalg.norm(anchor.astype(np.float64)));require(abs(norm-1)<1e-5,"actual native unit anchor")
    key=key_bytes(stable_key)
    require(pivots is None or (type(pivots)in (list,tuple)and len(pivots)>=count-8 and all(type(j)is int and 0<=j<32 for j in pivots)),"explicit bounded pinned source chart")
    old=np.stack([action(anchor,i)for i in range(8)])
    Q=old[:,:24].astype(np.float64)/norm
    require(np.max(np.abs(Q@Q.T-np.eye(8)))<1e-12,"actual Q8 orthogonal invariant")
    result=[x.copy()for x in old];records=[]
    E=np.eye(24)
    for k in range(8,count):
        best=None
        for j in (range(8)if pivots is None else (pivots[k-8],)):
            if j<8:
                h=hashlib.sha256(key+b"\0"+VERSION.encode()+bytes((k,j))).digest()
                v=np.array([1. if h[i]&1 else -1. for i in range(24)])/np.sqrt(24.)
            else:v=E[j-8]
            u=residual(v,Q);n=float(np.linalg.norm(u))
            if best is None or n>best[0]:best=(n,j,u)
        if pivots is None and best[0]<.10:
            # Guaranteed fallback: sum_j ||P_perp e_j||² = 24-rank.
            for j in range(24):
                u=residual(E[j],Q);n=float(np.linalg.norm(u))
                if n>best[0]:best=(n,8+j,u)
        n,j,u=best;require(n>=.10,"bounded nondegenerate projected source candidate")
        v=u/n;require(np.max(np.abs(Q@v))<2e-12 and abs(float(v@v)-1)<2e-12,"exact local frame orthogonality")
        Q=np.concatenate((Q,v[None,:]),axis=0);x=np.zeros(64,dtype=np.float32);x[:24]=(norm*v).astype(np.float32);result.append(x);records.append(dict(axis=k,pivot=j,residual_norm=n))
    out=np.stack(result)
    require(out[:8].tobytes()==old.tobytes(),"existing Q8 coordinates byte-preserved")
    return out,records

# Explicit future storage descriptor: ordinary exact same-anchor reads must
# keep original anchor identity, and always use pinned pivots. A perturbation
# is an experiment only, not permission to silently reinterpret an acquired row.
from dataclasses import dataclass
@dataclass(frozen=True)
class FrameDescriptor:
    version:str
    source_key_sha:str
    anchor_sha:str
    pivots:tuple

def make_descriptor(anchor,stable_key):
    out,records=frame(anchor,stable_key)
    d=FrameDescriptor(VERSION,hashlib.sha256(key_bytes(stable_key)).hexdigest(),hashlib.sha256(anchor.tobytes()).hexdigest(),tuple(r["pivot"]for r in records))
    return d,out

def read_descriptor(anchor,stable_key,descriptor,count=24,*,perturbation_probe=False):
    require(type(descriptor)is FrameDescriptor and descriptor.version==VERSION and descriptor.source_key_sha==hashlib.sha256(key_bytes(stable_key)).hexdigest(),"exact versioned stable source chart")
    require(type(perturbation_probe)is bool and (perturbation_probe or descriptor.anchor_sha==hashlib.sha256(anchor.tobytes()).hexdigest()),"changed anchor requires explicit versioned migration, not ordinary read")
    return frame(anchor,stable_key,count,pivots=descriptor.pivots)[0]
