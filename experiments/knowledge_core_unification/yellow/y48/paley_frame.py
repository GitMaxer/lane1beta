"""Detached conditional 48-source-context chart with exact prior 24 preservation."""
import hashlib
from dataclasses import dataclass
import numpy as np
VERSION="q8-conditional-paley48-v1"
def req(v,m):
    if not v:raise ValueError(m)
def sha(v):return hashlib.sha256(v.tobytes()).hexdigest()
def signs():
    # Paley type I, finite field F_23, q=3 mod 4.
    q=23;res={i*i%q for i in range(1,q)}
    H=np.ones((24,24),dtype=np.int8);H[1:,0]=-1
    for i in range(q):
        for j in range(q):
            H[i+1,j+1]=1 if i==j or (i-j)%q in res else -1
    V=H.astype(np.int64)
    req(np.array_equal(V@V.T,24*np.eye(24,dtype=np.int64)),"exact integer Hadamard identity")
    return H
@dataclass(frozen=True)
class Descriptor:
    version:str
    source_key_sha:str
    original_frame_sha:str
    signs_sha:str
def extend(frame24,source_key_sha,desc=None):
    req(type(frame24)is np.ndarray and frame24.dtype==np.float32 and frame24.shape==(24,64)and np.isfinite(frame24).all(),"actual finite original Q24 chart")
    req(type(source_key_sha)is str and len(source_key_sha)==64 and all(v in "0123456789abcdef"for v in source_key_sha),"exact stable source key digest")
    req(not np.any(frame24[:,24:]),"preserve observed giver role support")
    U=frame24[:,:24].astype(np.float64);n=np.linalg.norm(U,axis=1)
    req(np.max(np.abs(n-1))<1e-6 and np.max(np.abs(U@U.T-np.eye(24)))<1e-6,"prior actual orthogonal chart")
    H=signs();d=Descriptor(VERSION,source_key_sha,sha(frame24),sha(H))
    req(desc is None or type(desc)is Descriptor and desc==d,"changed source/chart must not silently reinterpret row")
    # New axes only: a second real unbiased basis in the same 24D role subspace.
    extra=np.zeros((24,64),np.float32);extra[:,:24]=(H.astype(np.float64)@U/np.sqrt(24.)).astype(np.float32)
    result=np.concatenate((frame24,extra));req(result[:24].tobytes()==frame24.tobytes(),"exact old 24 axis preservation")
    return d,result
