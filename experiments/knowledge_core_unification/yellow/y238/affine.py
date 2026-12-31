"""Detached affine inverse, preserving Wave15B independent factual validation."""
from dataclasses import dataclass,replace,field
from hashlib import sha256
import numpy as np
import zlib
from scipy.linalg import solve_triangular
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory,AffineBlock,_valid_key
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.erasure import TANGENT,CENTER
from experiments.knowledge_core_unification.hkb.superposition import Slot,TOL,LIMIT,_field,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y225.walsh import layout_arrays,gram,rhs_and_synthesis,synthesize
from ..y227.exact_gram import _pack,_unpack,gram_counts


def layout(memory,block):return sha256(encode(['yellow.affine.gram.v1',memory.codec,memory.owner._owner.namespace,memory.mode,memory.seed,memory.width,[(s.key,hex(s.mask)) for s in block.slots]])).hexdigest()


def tangent_gram(G):
    n=len(G)//4;B=G.reshape(n,4,n,4).transpose(0,2,1,3)
    return (TANGENT.T@(B@TANGENT)).transpose(0,2,1,3).reshape(3*n,3*n)


@dataclass(frozen=True)
class AffinePlan:
    layout:str
    keys:tuple
    dtype:str
    codec:str
    payload:bytes
    raw_bytes:int
    condition:float
    digest:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        d=sha256(encode([self.layout,self.keys,self.dtype,self.codec,self.raw_bytes,self.condition]));d.update(self.payload);return d.hexdigest()

    def content_current(self):
        try:return type(self.digest) is str and bool(self.digest) and self.digest==self.fingerprint()
        except (TypeError,ValueError,OverflowError):return False

    @classmethod
    def compile(cls,memory,block):
        require(type(memory) is AffineMemory and type(block) is AffineBlock and memory.current() and memory.content_current(),'current affine generation')
        require(any(p is block for p in memory.blocks),'block belongs to memory')
        s,ix,off=layout_arrays(block,memory.seed);G=gram(s,ix,off);H=tangent_gram(G);eig=np.linalg.eigvalsh(H)
        if not (len(eig) and eig[0]>0 and eig[-1]/eig[0]<LIMIT**2*(1-1e-8)):return None
        counts=gram_counts(G,memory.width);dtype,codec,payload,nbytes=_pack(counts[np.tril_indices(len(ix),-1)])
        p=cls(layout(memory,block),tuple(s.key for s in block.slots),dtype,codec,payload,nbytes,float(np.sqrt(eig[-1]/eig[0])))
        object.__setattr__(p,'digest',p.fingerprint())
        return p

    def nbytes(self):return len(encode([self.layout,self.keys,self.dtype,self.codec,self.raw_bytes,self.condition]))+len(self.digest)+len(self.payload)

    def reconstruct(self,idx,width):
        v=_unpack(self.payload,self.dtype,self.codec,self.raw_bytes);n=len(idx);G=np.eye(n);low=np.tril_indices(n,-1)
        require(len(v)==len(low[0]),'triangle count');G[low]=v/(width//2);G[(low[1],low[0])]=G[low];return G

    def decode(self,memory,block):
        """Geometric candidate only; batch() below separately checks factual witness."""
        if self.layout!=layout(memory,block) or not self.content_current() or self.keys!=tuple(s.key for s in block.slots):return None
        if not np.isfinite(block.vector).all():return None
        s,ix,off=layout_arrays(block,memory.seed);G=self.reconstruct(ix,memory.width);H=tangent_gram(G);L=np.linalg.cholesky(H)
        raw=rhs_and_synthesis(s,ix,off,block.vector);c=np.tile(CENTER,len(ix)//4);rhs=((raw-G@c).reshape(-1,4)@TANGENT).ravel()
        z=solve_triangular(L,rhs,lower=True,check_finite=False);z=solve_triangular(L.T,z,lower=False,check_finite=False)
        x=(z.reshape(-1,3)@TANGENT.T+CENTER).ravel()
        if not np.isfinite(x).all() or np.max(np.abs(synthesize(s,ix,off,x)-block.vector))>=TOL/2:return None
        rows={}
        for slot,a,b in zip(block.slots,off[:-1],off[1:],strict=True):
            f=_field(slot,x[a:b])
            if f is None:return None
            rows[slot.key]=f
        return rows


@dataclass(frozen=True)
class Batch:
    rows:tuple
    decoded:int
    planned:int
    exact:int
    witnesses:int


def batch(memory,plans,keys):
    require(type(memory) is AffineMemory and type(plans) is tuple and len(plans)==len(memory.blocks) and type(keys) is tuple and len(keys)<=4096,'bounded affine batch')
    def refused(status):return Batch(((status,None),)*len(keys),0,0,0,0)
    if not keys:return Batch((),0,0,0,0)
    if not memory.current():return refused('stale')
    if not memory.content_current():return refused('interference')
    pending={k for k in keys if _valid_key(k)};out={};decoded=planned=exact=witnesses=0
    for p,block in zip(plans,memory.blocks,strict=True):
        slots=tuple(s for s in block.slots if s.key in pending)
        if not slots:continue
        rows=None;decoded+=1
        if type(p) is AffinePlan:
            try:rows=p.decode(memory,block)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError,zlib.error):rows=None
        if rows is None:rows=block.decode(memory.seed);exact+=1
        else:planned+=1
        for slot in slots:
            key=slot.key;pending.discard(key)
            if rows is None:out[key]=('interference',None);continue
            # Independent current Atlas validation, NEVER used as decoder input.
            f=factual(memory.owner,_probe(key));witnesses+=1
            if not memory.current():return refused('stale')
            if Slot.from_facts(key,f)!=slot or np.max(abs(values(rows[key])-values(f.paired)))>TOL:
                out[key]=('interference',None)
            else:out[key]=('recovered',rows[key])
    if not memory.current():return refused('stale')
    return Batch(tuple(out.get(k,('missing',None)) if _valid_key(k) else ('missing',None) for k in keys),decoded,planned,exact,witnesses)
