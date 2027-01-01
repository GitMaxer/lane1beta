"""Error-bounded transient support for signed pair TensorSketch.

No mutation or renormalization of source h. Approximate omitted-coordinate
products are not an invertible transform; exact fallback remains explicit.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .tensor_sketch import TensorSketch, _frozen, _vec


@dataclass(frozen=True)
class SparseDecision:
    value: np.ndarray
    attempted: bool
    accepted: bool
    reason: str
    backend: str
    full_support: tuple[int,int]
    proposed_support: tuple[int,int]
    selected_support: tuple[int,int]
    full_pairs: int
    proposed_pairs: int
    realized_input_pairs: int
    # Algorithmic active pair counts: for direct exactly products; for event
    # see backend receipt product semantics. No hardware MAC claim here.
    attempted_input_pairs: int
    source_outer_norm: float
    truncation_outer_bound: float
    truncation_sketch_bound: float
    relative_outer_bound: float
    relative_sketch_outer_bound: float
    relative_sketch_bound: float | None
    uncertainty: float
    max_bucket_occupancy: int
    dropped_left_energy: float
    dropped_right_energy: float
    left_mask: np.ndarray
    right_mask: np.ndarray


def _normsq(x):
    with np.errstate(over='ignore',invalid='ignore'):
        v=float(np.dot(x,x))
    if not np.isfinite(v):
        raise FloatingPointError('nonfinite energy')
    if v<0:
        raise FloatingPointError('negative energy')
    return v


def _energy_order(x):
    ix=np.flatnonzero(x)
    ix=ix[np.argsort(-np.abs(x[ix]),kind='stable')]
    en=x[ix]**2
    total=float(en.sum())
    if not np.isfinite(total):
        raise FloatingPointError('nonfinite energy')
    # Stable direct tails; avoid 1-retained cumulative loss cancellation.
    dropped=np.r_[np.cumsum(en[::-1])[::-1],0.]
    return ix,dropped,total


def _pair_bound(drop_x,drop_y,energy_x,energy_y):
    # Orthogonal omitted supports E = (x_drop⊗y)+(x_keep⊗y_drop).
    # No renormalization and no overlapping coordinates in the two terms.
    sq=drop_x*energy_y+max(0.,energy_x-drop_x)*drop_y
    if not np.isfinite(sq):
        raise FloatingPointError('nonfinite outer error')
    return float(np.sqrt(max(0.,sq)))


@dataclass(frozen=True,init=False,slots=True)
class TransientSparsifier:
    operator: TensorSketch
    max_bucket_occupancy: int
    max_outer_error: float
    max_sketch_error: float
    min_pair_savings: float
    uncertainty_limit: float
    exact_mode: str
    approximate_mode: str

    def __init__(self,operator,max_outer_error=.10,max_sketch_error=.10,
                 min_pair_savings=.15,uncertainty_limit=.25,
                 exact_mode=None,approximate_mode='direct'):
        if not isinstance(operator,TensorSketch):raise TypeError('TensorSketch required')
        vals=np.asarray([max_outer_error,max_sketch_error,min_pair_savings,uncertainty_limit],float)
        if not np.isfinite(vals).all() or np.any(vals<0) or np.any(vals>1):
            raise ValueError('finite limits in [0,1] required')
        if exact_mode is None: exact_mode='dense' if operator.width<=64 else 'direct'
        if exact_mode not in ('dense','direct','event','fft') or approximate_mode not in ('direct','event'):
            raise ValueError('invalid exact/approximate backend')
        # Occupancy over ALL pair coordinates, including zero values.
        # Each column of signed hash matrix contributes one ±1 to exactly one
        # row; HH^T is diagonal with these counts. Operator norm sqrt(max).
        # Avoid persistent p*q table; bound is independent of current h.
        p,q=operator.left_hash.size,operator.right_hash.size;m=operator.width
        counts=np.zeros(m,np.int64)
        for i in range(p):
            counts+=np.bincount((operator.left_hash[i]+operator.right_hash)%m,minlength=m)
        occ=int(counts.max())
        object.__setattr__(self,'operator',operator)
        object.__setattr__(self,'max_bucket_occupancy',occ)
        for name,v in zip(('max_outer_error','max_sketch_error','min_pair_savings','uncertainty_limit'),vals):
            object.__setattr__(self,name,float(v))
        object.__setattr__(self,'exact_mode',exact_mode)
        object.__setattr__(self,'approximate_mode',approximate_mode)

    def bind(self,left,right,uncertainty=0.,fixed_fraction=None):
        """Return full receipt, fail closed to exact when proof is insufficient.

        fixed_fraction is a same-budget diagnostic ablation: prescribe a
        fraction of each nonzero support, still subject to the same guard.
        Default chooses minimum retained-product support under energy bounds.
        """
        op=self.operator
        x=_vec(left,len(op.left_hash),'left')
        y=_vec(right,len(op.right_hash),'right')
        if not np.isfinite(uncertainty) or not 0<=uncertainty<=1:
            raise ValueError('uncertainty must be finite scalar in [0,1]')
        if fixed_fraction is not None and (not np.isfinite(fixed_fraction) or not 0<fixed_fraction<=1):
            raise ValueError('fixed fraction must be in (0,1]')
        full_x=x!=0;full_y=y!=0
        nx,ny=int(full_x.sum()),int(full_y.sum())
        full_pairs=nx*ny
        energy_x,energy_y=_normsq(x),_normsq(y)
        outer_norm=float(np.sqrt(energy_x)*np.sqrt(energy_y))
        if not np.isfinite(outer_norm):raise FloatingPointError('nonfinite outer norm')
        # Receipt helper. In exact fallback, error is zero for returned
        # result; we preserve proposed truncation bounds separately.
        def pack(value,reason,attempted,accepted,kx,ky,maskx,masky,
                 ox=0.,sx=0.,rel_outer=0.,rel_sketch_outer=0.,rel_sketch=None,
                 dropped_x=0.,dropped_y=0.,attempted_pairs=0):
            selected=(int(maskx.sum()),int(masky.sum()))
            return SparseDecision(value,attempted,accepted,reason,
                self.approximate_mode if accepted else self.exact_mode,(nx,ny),(kx,ky),selected,
                full_pairs,kx*ky,selected[0]*selected[1],attempted_pairs,outer_norm,ox,sx,
                rel_outer,rel_sketch_outer,rel_sketch,float(uncertainty),self.max_bucket_occupancy,
                dropped_x,dropped_y,_frozen(maskx,np.bool_),_frozen(masky,np.bool_))
        def fallback(reason,kx=nx,ky=ny,attempted=False,**kw):
            return pack(op.bind_fast(x,y,self.exact_mode),reason,attempted,False,kx,ky,full_x,full_y,**kw)
        if outer_norm==0. or full_pairs==0:
            return fallback('zero_input')
        if uncertainty>self.uncertainty_limit:
            return fallback('uncertain')
        ix,tx,ex=_energy_order(x)
        iy,ty,ey=_energy_order(y)
        if ex<=0 or ey<=0:return fallback('zero_energy')
        # Combined sufficient error budget. S spectral norm <= sqrt(occ).
        # Bound relative to norm of unsketched full outer. A second gate
        # below checks bound relative to unknown full sketch conservatively.
        bound_scale=float(np.sqrt(self.max_bucket_occupancy))
        limit=min(self.max_outer_error,self.max_sketch_error/bound_scale)
        dx=tx/ex;dy=ty/ey
        if fixed_fraction is None:
            # Compact <=64 vectors: deterministic vectorized candidate grid.
            # Exclude zero kept support and choose minimum input products.
            drop2=dx[1:,None]+(1-dx[1:,None])*dy[None,1:]
            counts=np.arange(1,nx+1)[:,None]*np.arange(1,ny+1)[None,:]
            eligible=drop2<=limit*limit
            if not np.any(eligible):
                return fallback('no_bound')
            kmin=np.min(counts[eligible])
            tie=eligible&(counts==kmin)
            # Tie break by lower error then stable row-major order.
            flat=int(np.argmin(np.where(tie,drop2,np.inf)))
            a,b=np.unravel_index(flat,tie.shape)
            kx,ky=int(a)+1,int(b)+1
        else:
            kx=max(1,int(np.ceil(nx*fixed_fraction)))
            ky=max(1,int(np.ceil(ny*fixed_fraction)))
        dropx=float(tx[kx]);dropy=float(ty[ky])
        dropfrac_x=max(0.,min(1.,dropx/ex))
        dropfrac_y=max(0.,min(1.,dropy/ey))
        rel_o=float(np.sqrt(dropfrac_x+(1-dropfrac_x)*dropfrac_y))
        # Equivalently _pair_bound(dropx,dropy,ex,ey); normalized expression
        # avoids squaring an already very small/large outer norm.
        ox=rel_o*outer_norm
        sx=bound_scale*ox
        rel_s=bound_scale*rel_o
        if not np.isfinite(sx) or (rel_o>0 and ox==0):
            return fallback('finite_bound_guard',kx,ky)
        kw=dict(ox=ox,sx=sx,rel_outer=rel_o,rel_sketch_outer=rel_s,
                dropped_x=dropx,dropped_y=dropy)
        if rel_o>self.max_outer_error or rel_s>self.max_sketch_error:
            return fallback('outer_or_sketch_budget',kx,ky,**kw)
        if kx*ky>=full_pairs or (full_pairs-kx*ky)/full_pairs<self.min_pair_savings:
            return fallback('insufficient_pair_savings',kx,ky,**kw)
        maskx=np.zeros(x.size,dtype=bool);masky=np.zeros(y.size,dtype=bool)
        maskx[ix[:kx]]=True;masky[iy[:ky]]=True
        a=np.where(maskx,x,0.);b=np.where(masky,y,0.)
        approx=op.bind_fast(a,b,self.approximate_mode)
        approx_norm=float(np.linalg.norm(approx))
        denom=approx_norm-sx
        rel_sketch=(sx/denom if denom>0 else None)
        kw.update(rel_sketch=rel_sketch,attempted_pairs=kx*ky)
        if rel_sketch is None or rel_sketch>self.max_sketch_error:
            return fallback('relative_sketch_budget',kx,ky,True,**kw)
        return pack(approx,'accepted',True,True,kx,ky,maskx,masky,**kw)
