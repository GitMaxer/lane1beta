"""Known erasure Walsh Gram downdate, detached candidate-only."""
from dataclasses import dataclass
import numpy as np
import zlib
from scipy.linalg import solve_triangular
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory,AffineBlock
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.erasure import TANGENT,CENTER,restore
from experiments.knowledge_core_unification.hkb.superposition import LIMIT,TOL,_field
from ..y225.walsh import layout_arrays,rhs_and_synthesis,synthesize
from ..y238.affine import AffinePlan,layout,tangent_gram


def erased_rows(signs,idx,off,erased):
    """Integer signed Walsh rows at exactly the known missing indices."""
    parity=np.array([i.bit_count()&1 for i in range(signs.shape[1])],dtype=np.int16)
    H=1-2*parity[np.bitwise_and(erased[:,None],idx[None,:])]
    widths=np.diff(off);return H*np.repeat(signs[:,erased].T,widths,axis=1)


@dataclass(frozen=True)
class Recovery:
    rows:dict|None
    method:str
    removed:int
    execution_permitted:bool=False


def recover(memory,block,plan,damaged):
    require(type(memory) is AffineMemory and type(block) is AffineBlock and type(plan) is AffinePlan,'explicit affine layout')
    require(type(damaged) is np.ndarray and damaged.shape==(memory.width,) and damaged.dtype.kind=='f' and not np.isinf(damaged).any(),'known coordinate erasure vector')
    if not memory.current() or not memory.content_current() or not any(p is block for p in memory.blocks):return Recovery(None,'stale_or_interference',0)
    if plan.layout!=layout(memory,block) or plan.digest!=plan.fingerprint():return Recovery(None,'invalid_layout',0)
    missing=np.flatnonzero(np.isnan(damaged));live=~np.isnan(damaged)
    def fallback(reason):
        rows=restore(block.slots,memory.seed,damaged,simplex=True)
        return Recovery(rows,reason,len(missing)) if memory.current() else Recovery(None,'stale',len(missing))
    try:
        signs,idx,off=layout_arrays(block,memory.seed);n=len(idx);free=3*n//4
        if int(live.sum())<free:return Recovery(None,'rank_budget',len(missing))
        G=plan.reconstruct(idx,memory.width)
        if len(missing):
            Z=erased_rows(signs,idx,off,missing).astype(np.float64)
            # ±1 products and sums ≤512 are exact binary64 integers.
            G-=Z.T@Z/memory.width
        H=tangent_gram(G);eig=np.linalg.eigvalsh(H)
        if eig[0]<=0 or eig[-1]/eig[0]>=LIMIT**2*(1-1e-8):return fallback('condition_fallback')
        L=np.linalg.cholesky(H);b=np.where(live,damaged,0.);c=np.tile(CENTER,n//4)
        raw=rhs_and_synthesis(signs,idx,off,b);rhs=((raw-G@c).reshape(-1,4)@TANGENT).ravel()
        z=solve_triangular(L,rhs,lower=True,check_finite=False);z=solve_triangular(L.T,z,lower=False,check_finite=False)
        x=(z.reshape(-1,3)@TANGENT.T+CENTER).ravel();y=synthesize(signs,idx,off,x)
        if not np.isfinite(x).all() or np.max(np.abs(y[live]-damaged[live]))>=TOL/2:return fallback('residual_fallback')
        rows={}
        for slot,a,b in zip(block.slots,off[:-1],off[1:],strict=True):
            f=_field(slot,x[a:b])
            if f is None:return fallback('field_fallback')
            rows[slot.key]=f
        if not memory.current():return Recovery(None,'stale',len(missing))
        return Recovery(rows,'downdate',len(missing))
    except (ValueError,np.linalg.LinAlgError,FloatingPointError,zlib.error):return fallback('numeric_fallback')
