"""Detached layout-only HKB Gram operator, exact integer cross-binding spectra."""
from dataclasses import dataclass,field
from hashlib import shake_256, sha256
import numpy as np
from scipy.linalg import solve_triangular
from experiments.knowledge_core_unification.hkb.contract import encode, require
from experiments.knowledge_core_unification.hkb.superposition import Memory, Page, LIMIT, TOL, _field
from experiments.knowledge_core_unification.hkb.readplan import _layout


def butterfly(a):
    """Unnormalized Sylvester WHT across final axis, no dense H."""
    x=np.array(a, copy=True, order='C');n=x.shape[-1]
    require(n in (256,512), 'working width')
    h=1
    while h<n:
        v=x.reshape(-1,n//(2*h),2*h)
        left=v[...,:h].copy();right=v[...,h:].copy()
        v[...,:h]=left+right;v[...,h:]=left-right
        h*=2
    return x


def layout_arrays(page,seed):
    width=len(page.vector)
    signs=[];indices=[];offset=[0]
    for slot in page.slots:
        digest=shake_256(encode(['hkb.bind.v1',seed,slot.key])).digest(width//8)
        s=1-2*np.unpackbits(np.frombuffer(digest,dtype=np.uint8)).astype(np.int16)
        cols=[j for i in slot.indices() for j in (3*i,3*i+1,3*i+2,192+i)]
        c=np.array(cols,dtype=np.int32)
        if width==512: c=2*c+c%2
        signs.append(s);indices.extend(c);offset.append(len(indices))
    return np.array(signs,dtype=np.int16),np.array(indices,dtype=np.int32),tuple(offset)


def gram(signs,indices,offset):
    n=len(indices);width=signs.shape[1];G=np.eye(n)
    pairs=np.triu_indices(len(signs),1)
    # Bounded batches; every sum ≤512, exact int16 butterfly.
    for start in range(0,len(pairs[0]),64):
        a,b=(p[start:start+64] for p in pairs)
        spectrum=butterfly(signs[a]*signs[b])
        for i,j,seq in zip(a,b,spectrum,strict=True):
            fi,ti=offset[i:i+2];fj,tj=offset[j:j+2]
            block=seq[np.bitwise_xor(indices[fi:ti,None],indices[None,fj:tj])]/width
            G[fi:ti,fj:tj]=block;G[fj:tj,fi:ti]=block.T
    return G


def synthesize(signs,indices,offset,x):
    width=signs.shape[1];root=np.sqrt(width)
    lanes=np.zeros(signs.shape)
    for i,(a,b) in enumerate(zip(offset[:-1],offset[1:],strict=True)):
        lanes[i,indices[a:b]]=x[a:b]
    return np.sum(signs*butterfly(lanes)/root,axis=0)


def rhs_and_synthesis(signs,indices,offset,signal,x=None):
    width=signs.shape[1];root=np.sqrt(width)
    spectra=butterfly(signs*signal)/root
    rhs=np.concatenate([spectra[i,indices[a:b]] for i,(a,b) in enumerate(zip(offset[:-1],offset[1:],strict=True))])
    return rhs if x is None else (rhs,synthesize(signs,indices,offset,x))


@dataclass(frozen=True)
class WalshPlan:
    layout: str
    keys: tuple
    width: int
    offset: tuple
    signs: bytes
    indices: bytes
    factor: bytes
    condition: float
    digest:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        d=sha256(encode([self.layout,self.keys,self.width,self.offset,self.condition]))
        for blob in (self.signs,self.indices,self.factor): d.update(blob)
        return d.hexdigest()

    def content_current(self):
        try:return type(self.digest) is str and bool(self.digest) and self.digest==self.fingerprint()
        except (TypeError,ValueError,OverflowError):return False

    @classmethod
    def compile(cls,memory,page):
        require(type(memory) is Memory and type(page) is Page and memory.current() and memory.content_current(), 'current generation required')
        require(any(p is page for p in memory.pages), 'page does not belong to generation')
        s,idx,offset=layout_arrays(page,memory.seed)
        G=gram(s,idx,offset)
        eig=np.linalg.eigvalsh(G)
        if not (len(eig) and eig[0]>0 and eig[-1]/eig[0] < LIMIT**2*(1-1e-8)):
            return None
        L=np.linalg.cholesky(G)
        # Pack lower triangle, reconstruct factor only at read time.
        packed=L[np.tril_indices(len(idx))].astype('<f8').tobytes()
        from dataclasses import replace
        plan=cls(_layout(memory,page),tuple(slot.key for slot in page.slots),memory.width,offset,
                   s.astype(np.int8).tobytes(),idx.astype('<u2').tobytes(),packed,float(np.sqrt(eig[-1]/eig[0])))
        object.__setattr__(plan,'digest',plan.fingerprint())
        return plan

    def _decode(self,page):
        s=np.frombuffer(self.signs,np.int8).reshape(-1,self.width)
        idx=np.frombuffer(self.indices,'<u2').astype(np.intp);n=len(idx)
        L=np.zeros((n,n));L[np.tril_indices(n)]=np.frombuffer(self.factor,'<f8')
        rhs=rhs_and_synthesis(s,idx,self.offset,page.vector)
        x=solve_triangular(L,rhs,lower=True,check_finite=False)
        x=solve_triangular(L.T,x,lower=False,check_finite=False)
        reconstructed=synthesize(s,idx,self.offset,x)
        residual=float(np.max(np.abs(reconstructed-page.vector)))
        if not np.all(np.isfinite(x)) or not residual < TOL/2:
            return None,'residual_fallback'
        out={}
        for slot,a,b in zip(page.slots,self.offset[:-1],self.offset[1:],strict=True):
            f=_field(slot,x[a:b])
            if f is None:return None,'field_fallback'
            out[slot.key]=f
        return out,'walsh'

    def recover_page(self,memory):
        # Reuse layout only. Never reuse data, never accept a stale or altered M.
        if not memory.current():return 'stale',None,'none'
        if not memory.content_current() or not self.content_current():return 'interference',None,'none'
        for page in memory.pages:
            if tuple(s.key for s in page.slots)!=self.keys:continue
            if _layout(memory,page)!=self.layout:return 'stale_layout',None,'none'
            signs,indices,offset=layout_arrays(page,memory.seed)
            if (self.width!=memory.width or self.offset!=offset or
                    self.signs!=signs.astype(np.int8).tobytes() or
                    self.indices!=indices.astype('<u2').tobytes()):
                return 'interference',None,'none'
            try:
                rows,method=self._decode(page)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                rows,method=None,'numeric_fallback'
            if rows is None:rows=page.unbind(memory.seed)
            if not memory.current():return 'stale',None,method
            return ('recovered',rows,method) if rows is not None else ('interference',None,method)
        return 'missing',None,'none'

    def nbytes(self):
        return len(encode([self.layout,self.keys,self.width,self.offset,self.condition]))+len(self.signs)+len(self.indices)+len(self.factor)+len(self.digest)
