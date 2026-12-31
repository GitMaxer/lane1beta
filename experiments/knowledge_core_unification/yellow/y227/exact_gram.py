"""Lossless dyadic layout-only Gram: shared HKB state remains the sole value source."""
from dataclasses import dataclass,replace,field
from hashlib import sha256
import zlib
import numpy as np
from scipy.linalg import solve_triangular
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page,LIMIT,TOL,_field
from experiments.knowledge_core_unification.hkb.readplan import _layout
from ..y225.walsh import layout_arrays,gram,rhs_and_synthesis,synthesize


def xor_blocks(idx,off):
    for i,(a,b) in enumerate(zip(off[:-1],off[1:],strict=True)):
        for c,d in zip(off[i+1:-1],off[i+2:],strict=True):
            v=np.bitwise_xor(idx[a:b,None],idx[None,c:d]);_,first,inverse=np.unique(v,return_index=True,return_inverse=True)
            yield a,b,c,d,first,inverse.reshape(v.shape)


def gram_counts(G,width):
    k=np.rint(G*(width//2)).astype(np.int16)
    require(np.array_equal(k/(width//2),G),'not a dyadic Walsh Gram')
    return k


def _pack(k):
    dtype='i1' if k.size==0 or (np.min(k)>=-128 and np.max(k)<=127) else '<i2'
    raw=k.astype(dtype).tobytes();packed=zlib.compress(raw,level=6)
    codec='zlib' if len(packed)<len(raw) else 'raw'
    return dtype,codec,packed if codec=='zlib' else raw,len(raw)


def _unpack(payload,dtype,codec,nbytes):
    require(type(nbytes) is int and 0<=nbytes<=512*512*2,'bounded counts')
    if codec=='zlib':
        d=zlib.decompressobj();raw=d.decompress(payload,nbytes+1)
        require(d.eof and not d.unused_data and not d.unconsumed_tail,'invalid compressed counts')
    else:
        require(codec=='raw','count codec');raw=payload
    require(len(raw)==nbytes and dtype in ('i1','<i2'),'count length')
    return np.frombuffer(raw,dtype)


@dataclass(frozen=True)
class GramPlan:
    layout:str
    keys:tuple
    mode:str
    dtype:str
    codec:str
    payload:bytes
    raw_bytes:int
    condition:float
    digest:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        d=sha256(encode([self.layout,self.keys,self.mode,self.dtype,self.codec,self.raw_bytes,self.condition]));d.update(self.payload);return d.hexdigest()

    def content_current(self):
        try:return type(self.digest) is str and bool(self.digest) and self.digest==self.fingerprint()
        except (TypeError,ValueError,OverflowError):return False

    @classmethod
    def compile(cls,memory,page,mode):
        require(type(memory) is Memory and type(page) is Page and mode in ('triangle','xor') and memory.current() and memory.content_current(),'current memory')
        require(any(p is page for p in memory.pages),'page belongs to generation')
        s,idx,off=layout_arrays(page,memory.seed);G=gram(s,idx,off);eig=np.linalg.eigvalsh(G)
        if not (len(eig) and eig[0]>0 and eig[-1]/eig[0]<LIMIT**2*(1-1e-8)):return None
        counts=gram_counts(G,memory.width)
        if mode=='triangle':v=counts[np.tril_indices(len(idx),-1)]
        else:
            parts=[counts[a:b,c:d].ravel()[first] for a,b,c,d,first,_ in xor_blocks(idx,off)]
            v=np.concatenate(parts) if parts else np.empty(0,np.int16)
        dtype,codec,payload,nbytes=_pack(v)
        p=cls(_layout(memory,page),tuple(s.key for s in page.slots),mode,dtype,codec,payload,nbytes,float(np.sqrt(eig[-1]/eig[0])))
        object.__setattr__(p,'digest',p.fingerprint())
        return p

    def reconstruct(self,idx,off,width):
        v=_unpack(self.payload,self.dtype,self.codec,self.raw_bytes);n=len(idx);G=np.eye(n)
        if self.mode=='triangle':
            low=np.tril_indices(n,-1);require(len(v)==len(low[0]),'triangle count')
            G[low]=v/(width//2);G[(low[1],low[0])]=G[low]
        else:
            require(self.mode=='xor','gram mode');pos=0
            for a,b,c,d,first,inverse in xor_blocks(idx,off):
                k=len(first);require(pos+k<=len(v),'xor count')
                block=v[pos:pos+k][inverse]/(width//2);pos+=k
                G[a:b,c:d]=block;G[c:d,a:b]=block.T
            require(pos==len(v),'trailing xor count')
        return G

    def nbytes(self):return len(encode([self.layout,self.keys,self.mode,self.dtype,self.codec,self.raw_bytes,self.condition]))+len(self.payload)+len(self.digest)

    def _decode(self,memory,page):
        signs,idx,off=layout_arrays(page,memory.seed);G=self.reconstruct(idx,off,memory.width)
        L=np.linalg.cholesky(G);rhs=rhs_and_synthesis(signs,idx,off,page.vector)
        x=solve_triangular(L,rhs,lower=True,check_finite=False);x=solve_triangular(L.T,x,lower=False,check_finite=False)
        if not np.all(np.isfinite(x)) or np.max(np.abs(synthesize(signs,idx,off,x)-page.vector))>=TOL/2:return None
        rows={}
        for slot,a,b in zip(page.slots,off[:-1],off[1:],strict=True):
            f=_field(slot,x[a:b])
            if f is None:return None
            rows[slot.key]=f
        return rows

    def recover_page(self,memory):
        if not memory.current():return 'stale',None,'none'
        if not memory.content_current() or not self.content_current():return 'interference',None,'none'
        for page in memory.pages:
            if tuple(s.key for s in page.slots)!=self.keys:continue
            if _layout(memory,page)!=self.layout:return 'stale_layout',None,'none'
            try:rows=self._decode(memory,page)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError,zlib.error):rows=None
            method=self.mode if rows is not None else 'svd_fallback'
            if rows is None:rows=page.unbind(memory.seed)
            if not memory.current():return 'stale',None,method
            return ('recovered',rows,method) if rows is not None else ('interference',None,method)
        return 'missing',None,'none'
