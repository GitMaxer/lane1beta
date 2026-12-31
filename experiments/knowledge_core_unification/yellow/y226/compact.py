"""Detached memory-efficient HKB solver: quantized factor or matrix-free CG."""
from dataclasses import dataclass,replace,field
from hashlib import sha256
import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import LinearOperator,cg
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page,LIMIT,_field
from experiments.knowledge_core_unification.hkb.readplan import _layout
from ..y225.walsh import layout_arrays,gram,rhs_and_synthesis,synthesize

PREC={'half':'<f2','single':'<f4'}
MAX_REFINE=8
MAX_CG=192

@dataclass(frozen=True)
class CompactPlan:
    layout:str
    keys:tuple
    mode:str
    factor:bytes
    condition:float
    digest:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        d=sha256(encode([self.layout,self.keys,self.mode,self.condition]));d.update(self.factor);return d.hexdigest()

    def content_current(self):
        try:return type(self.digest) is str and bool(self.digest) and self.digest==self.fingerprint()
        except (TypeError,ValueError,OverflowError):return False

    @classmethod
    def compile(cls,memory,page,mode):
        require(type(memory) is Memory and type(page) is Page and mode in (*PREC,'cg') and memory.current() and memory.content_current(),'current memory/layout')
        require(any(p is page for p in memory.pages),'page not in generation')
        s,ix,off=layout_arrays(page,memory.seed)
        G=gram(s,ix,off);eig=np.linalg.eigvalsh(G)
        if not (len(eig) and eig[0]>0 and eig[-1]/eig[0]<LIMIT**2*(1-1e-8)):return None
        packed=b''
        if mode in PREC:
            L=np.linalg.cholesky(G);f=L[np.tril_indices(len(ix))].astype(PREC[mode]);packed=f.tobytes()
            if not np.all(np.isfinite(f)):return None
        p=cls(_layout(memory,page),tuple(s.key for s in page.slots),mode,packed,float(np.sqrt(eig[-1]/eig[0])))
        object.__setattr__(p,'digest',p.fingerprint())
        return p

    def nbytes(self):return len(encode([self.layout,self.keys,self.mode,self.condition]))+len(self.factor)+len(self.digest)

    def _decode(self,memory,page):
        signs,idx,off=layout_arrays(page,memory.seed);n=len(idx)
        def adjoint(v):return rhs_and_synthesis(signs,idx,off,v)
        def apply(x):return synthesize(signs,idx,off,x)
        rhs=adjoint(page.vector)
        steps=0
        if self.mode=='cg':
            def callback(x):
                nonlocal steps;steps+=1
            A=LinearOperator((n,n),matvec=lambda x:adjoint(apply(x)),dtype=np.float64)
            x,info=cg(A,rhs,rtol=1e-14,atol=0.0,maxiter=MAX_CG,callback=callback)
            if info!=0:return None,steps,'cg_fallback',float('inf')
        else:
            L=np.zeros((n,n));L[np.tril_indices(n)]=np.frombuffer(self.factor,PREC[self.mode])
            def solve(v):
                y=solve_triangular(L,v,lower=True,check_finite=False)
                return solve_triangular(L.T,y,lower=False,check_finite=False)
            x=solve(rhs)
            # Residual is measured in the actual distributed coordinates.
            for k in range(MAX_REFINE):
                r=page.vector-apply(x);g=adjoint(r)
                # diag(A^T A)=1, so lambda_min >= 1/cond(G). Numeric estimate, not formal bound.
                e=float(np.linalg.norm(g))*self.condition**2*(1+1e-8)
                if e<1e-12:break
                x+=solve(g);steps+=1
        r=page.vector-apply(x);g=adjoint(r)
        e=float(np.linalg.norm(g))*self.condition**2*(1+1e-8)
        if not (np.all(np.isfinite(x)) and e<1e-11 and np.max(np.abs(r))<1e-10):
            return None,steps,'residual_fallback',e
        result={}
        for slot,a,b in zip(page.slots,off[:-1],off[1:],strict=True):
            f=_field(slot,x[a:b])
            if f is None:return None,steps,'field_fallback',e
            result[slot.key]=f
        return result,steps,self.mode,e

    def recover_page(self,memory):
        if not memory.current():return 'stale',None,'none',0,None
        if not memory.content_current() or not self.content_current():return 'interference',None,'none',0,None
        for page in memory.pages:
            if tuple(s.key for s in page.slots)!=self.keys:continue
            if _layout(memory,page)!=self.layout:return 'stale_layout',None,'none',0,None
            try:rows,n,method,e=self._decode(memory,page)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):rows,n,method,e=None,0,'numeric_fallback',None
            if rows is None:rows=page.unbind(memory.seed)
            if not memory.current():return 'stale',None,method,n,e
            return ('recovered',rows,method,n,e) if rows is not None else ('interference',None,method,n,e)
        return 'missing',None,'none',0,None
