"""Experimental block-local unitary operators, inverse and observed-pair fitting.

No native neuron simulator. All vectors have exactly the declared complex
width; the interleaved-real interface preserves its corresponding real width.
A sparse composition stores sequential layers, rather than silently pretending
a product of overlapping pairs is still a single disjoint-pair layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .phasors import pack_complex, unpack_real
from .learn_phase import paired, row_keys, relative_error


def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _groups(groups, width=None):
    raw=tuple(tuple(g) for g in groups)
    if not raw or any(not g for g in raw):
        raise ValueError("nonempty blocks required")
    if any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) for g in raw for i in g):
        raise ValueError("integer coordinates required")
    flat=[int(i) for g in raw for i in g]
    n=len(flat)
    if sorted(flat)!=list(range(n)) or (width is not None and n!=width):
        raise ValueError("blocks must partition all coordinates exactly once")
    return tuple(tuple(int(i) for i in g) for g in raw)


def role_groups(widths):
    if not len(widths) or any(not isinstance(d,(int,np.integer)) or isinstance(d,(bool,np.bool_)) or d<1 for d in widths):
        raise ValueError("positive integer block widths required")
    o=0; groups=[]
    for d in widths:
        groups.append(tuple(range(o,o+d))); o+=d
    return tuple(groups)


def givens(theta, phase):
    """Complex Givens in row convention; unitary, determinant 1."""
    if np.iscomplexobj(theta) or np.iscomplexobj(phase) or not np.isfinite([theta,phase]).all():
        raise ValueError("finite real angles required")
    c,s=np.cos(theta),np.sin(theta)*np.exp(1j*phase)
    return np.array([[c,s],[-s.conjugate(),c]],dtype=np.complex128)


@dataclass(frozen=True)
class LocalUnitary:
    """Disjoint local complex blocks y[group] = x[group] @ block."""
    groups: tuple[tuple[int,...],...]
    blocks: tuple[np.ndarray,...]

    def __post_init__(self):
        g=_groups(self.groups)
        if len(g)!=len(self.blocks):
            raise ValueError("one block per group")
        b=[]
        for ids,mat in zip(g,self.blocks):
            mat=np.asarray(mat,dtype=np.complex128)
            d=len(ids)
            if mat.shape!=(d,d) or not np.isfinite(mat).all():
                raise ValueError("invalid unitary block shape or values")
            if not np.allclose(mat.conj().T@mat,np.eye(d),atol=2e-10,rtol=0):
                raise ValueError("block is not unitary")
            b.append(np.ascontiguousarray(mat))
        object.__setattr__(self,"groups",g)
        # Bucket blocks of identical size into vectorized execution. Static
        # cached payload is counted separately; no dense full-width map.
        sizes=sorted({len(ids) for ids in g})
        batches=[]
        views=[None]*len(g)
        for size in sizes:
            entries=[i for i,ids in enumerate(g) if len(ids)==size]
            coords=np.asarray([g[i]for i in entries],dtype=np.int64)
            mats=np.asarray([b[i]for i in entries],dtype=np.complex128)
            coords,mats=_freeze(coords),_freeze(mats)
            batches.append((coords,mats))
            # Individual blocks are immutable views into the only stored
            # matrix payload; no second copy for vectorized evaluation.
            for j,i in enumerate(entries):
                views[i]=mats[j]
        object.__setattr__(self,"blocks",tuple(views))
        object.__setattr__(self,"batches",tuple(batches))

    @property
    def width(self):
        return sum(map(len,self.groups))

    @property
    def dof(self):
        """Real Lie-group degrees of freedom for unitary blocks, excluding topology."""
        return sum(len(g)**2 for g in self.groups)

    @property
    def complex_products(self):
        # Dense block multiply uses k^2 complex products per block per row.
        return self.dof

    @property
    def complex_additions(self):
        return sum(len(g)*(len(g)-1)for g in self.groups)

    @property
    def parameter_nbytes(self):
        # Stored complex128 block matrices plus int64 coordinate description;
        # Python container/header overhead excluded.
        return sum(i.nbytes+m.nbytes for i,m in self.batches)

    @property
    def cache_nbytes(self):
        # No duplicated numeric payload: self.blocks are immutable views.
        return 0

    def apply(self,z):
        z=np.asarray(z)
        if not z.ndim or z.shape[-1]!=self.width or not np.isfinite(z).all():
            raise ValueError("width or nonfinite input")
        out=np.empty_like(z,dtype=np.result_type(z.dtype,np.complex128))
        for coords,mats in self.batches:
            # Group axis and group-coordinate axis are separate. A single
            # batched contraction handles all equally sized disjoint groups.
            out[...,coords]=np.einsum("...gi,gij->...gj",z[...,coords],mats,optimize=False)
        return out

    def apply_real(self,x):
        return pack_complex(self.apply(unpack_real(x)))

    def inverse(self):
        return LocalUnitary(self.groups,tuple(b.conj().T for b in self.blocks))

    def then(self,other):
        return UnitaryPath((self,)).then(other)

    def as_dense(self):
        """Materialize only as test reference; not part of fast application."""
        out=np.zeros((self.width,self.width),dtype=np.complex128)
        for group,b in zip(self.groups,self.blocks):
            out[np.ix_(group,group)]=b
        return out


@dataclass(frozen=True)
class UnitaryPath:
    operators: tuple[LocalUnitary,...]

    def __post_init__(self):
        ops=tuple(self.operators)
        if not ops or any(not isinstance(op,LocalUnitary)or op.width!=ops[0].width for op in ops):
            raise ValueError("path requires same-width local unitary layers")
        object.__setattr__(self,"operators",ops)

    @property
    def width(self):
        return self.operators[0].width

    @property
    def complex_products(self):
        return sum(op.complex_products for op in self.operators)

    def apply(self,z):
        for op in self.operators:
            z=op.apply(z)
        return z

    def inverse(self):
        return UnitaryPath(tuple(op.inverse() for op in self.operators[::-1]))

    def then(self,other):
        if isinstance(other,LocalUnitary):
            return UnitaryPath(self.operators+(other,))
        if isinstance(other,UnitaryPath):
            return UnitaryPath(self.operators+other.operators)
        raise TypeError("expected unitary layer or path")


def _procrustes(x,y,min_sv_ratio=1e-8):
    """Fit W from observed row pairs x W ≈ y, with rank qualification."""
    m=x.conj().T@y
    u,s,vh=np.linalg.svd(m,full_matrices=False)
    ratio=float(s[-1]/max(s[0],1e-300))
    if s[0]<=1e-15 or ratio<min_sv_ratio:
        raise ValueError("rank-deficient or unsupported block")
    return u@vh,ratio


@dataclass(frozen=True)
class UnitaryAcquisition:
    operator: LocalUnitary|None
    status: str
    cal_error: float|None
    fit_error: float|None
    assignment_gap: float|None
    min_sv_ratio: float|None
    fit_count: int
    cal_count: int
    dof: int
    topology: tuple[tuple[int,...],...]|None


def _qual_inputs(fit_x,fit_y,cal_x,cal_y,min_sv_ratio,max_cal_error):
    x,y=paired(fit_x,fit_y); cx,cy=paired(cal_x,cal_y)
    if x.shape[1]!=cx.shape[1] or not np.isfinite([min_sv_ratio,max_cal_error]).all() or min_sv_ratio<0 or max_cal_error<0:
        raise ValueError("invalid qualification configuration")
    a,b=row_keys(x),row_keys(cx)
    if len(set(a))!=len(a)or len(set(b))!=len(b)or set(a)&set(b):
        raise ValueError("duplicate or reused source rows")
    return x,y,cx,cy


def _finish(x,y,cx,cy,groups,blocks,ratio,gap,max_cal_error,max_dof):
    dof=sum(len(g)**2 for g in groups)
    if max_dof is not None and dof>max_dof:
        return UnitaryAcquisition(None,"budget_refused",None,None,gap,ratio,len(x),len(cx),dof,groups)
    op=LocalUnitary(groups,blocks)
    fit_err=relative_error(y,op.apply(x)); cal_err=relative_error(cy,op.apply(cx))
    status="qualified" if cal_err<=max_cal_error else "calibration_refused"
    return UnitaryAcquisition(op if status=="qualified" else None,status,cal_err,fit_err,gap,ratio,len(x),len(cx),dof,groups)


def fit_known_blocks(fit_x,fit_y,cal_x,cal_y,groups,*,min_sv_ratio=1e-8,max_cal_error=.35,max_dof=None):
    """Unitary Procrustes with an explicit block topology from input contract."""
    x,y,cx,cy=_qual_inputs(fit_x,fit_y,cal_x,cal_y,min_sv_ratio,max_cal_error)
    g=_groups(groups,x.shape[1])
    dof=sum(len(ids)**2 for ids in g)
    if max_dof is not None and dof>max_dof:
        return UnitaryAcquisition(None,"budget_refused",None,None,None,None,len(x),len(cx),dof,g)
    blocks=[]; ratios=[]
    try:
        for ids in g:
            b,r=_procrustes(x[:,ids],y[:,ids],min_sv_ratio)
            blocks.append(b); ratios.append(r)
    except ValueError:
        return UnitaryAcquisition(None,"rank_refused",None,None,None,None,len(x),len(cx),dof,g)
    return _finish(x,y,cx,cy,g,blocks,min(ratios),None,max_cal_error,max_dof)


def _best_two_matching(cost):
    """Exact best and second-best perfect matchings using local subset DP.

    Requires small even groups. This is training-time computation only;
    inference is vectorized pair-local O(width). Distinct matching runner-up
    provides assignment ambiguity witness.
    """
    n=cost.shape[0]
    @lru_cache(maxsize=None)
    def solve(mask):
        if mask==0:
            return ((0.,()),)
        i=(mask&-mask).bit_length()-1
        rest=mask^(1<<i)
        candidates=[]
        while rest:
            j=(rest&-rest).bit_length()-1
            rest^=1<<j
            if np.isfinite(cost[i,j]):
                for v,tail in solve(mask^(1<<i)^(1<<j)):
                    candidates.append((float(cost[i,j]+v),((i,j),)+tail))
        candidates.sort(key=lambda t:(t[0],t[1]))
        return tuple(candidates[:2])
    return solve((1<<n)-1)


def acquire_local_pairs(fit_x,fit_y,cal_x,cal_y,role_widths,*,max_cal_error=.35,min_sv_ratio=1e-8,min_assignment_gap=.005,max_dof=None):
    """Infer disjoint pair topology solely from paired FIT transitions.

    Cross-role edges forbidden. Each possible within-role pair is fitted;
    exact minimum-residual matching and runner-up quantify ambiguity. CAL
    source rows independently qualify the resulting unitary operator. Weak
    or unidentifiable topology abstains. Complexity bounded by role<=16.
    """
    x,y,cx,cy=_qual_inputs(fit_x,fit_y,cal_x,cal_y,min_sv_ratio,max_cal_error)
    roles=role_groups(role_widths)
    if sum(map(len,roles))!=x.shape[1] or any(len(r)%2 or len(r)>16 for r in roles):
        raise ValueError("even role widths <=16 partition required")
    if not np.isfinite(min_assignment_gap)or min_assignment_gap<0:
        raise ValueError("nonnegative assignment gap required")
    expected_dof=2*x.shape[1]
    if max_dof is not None and expected_dof>max_dof:
        return UnitaryAcquisition(None,"budget_refused",None,None,None,None,len(x),len(cx),expected_dof,None)
    blocks=[]; groups=[]; ratios=[]; gaps=[]
    for ids in roles:
        n=len(ids); costs=np.full((n,n),np.inf); pair={}
        denom=max(float(np.linalg.norm(y[:,ids])**2),1e-300)
        for i in range(n):
            for j in range(i+1,n):
                blockids=(ids[i],ids[j]); xx=x[:,blockids]; yy=y[:,blockids]
                try:b,r=_procrustes(xx,yy,min_sv_ratio)
                except ValueError:continue
                costs[i,j]=float(np.linalg.norm(xx@b-yy)**2)/denom
                pair[i,j]=b,r
        solutions=_best_two_matching(costs)
        if not solutions:
            return UnitaryAcquisition(None,"rank_refused",None,None,None,None,len(x),len(cx),expected_dof,None)
        best,pairs=solutions[0]
        # Role width 2 has one possible topology: assignment gap irrelevant.
        gap=float(solutions[1][0]-best) if len(solutions)>1 else float("inf")
        gaps.append(gap)
        for i,j in pairs:
            b,r=pair[i,j]; groups.append((ids[i],ids[j])); blocks.append(b); ratios.append(r)
    gap=min(gaps)
    if gap<min_assignment_gap:
        return UnitaryAcquisition(None,"ambiguous",None,None,gap,min(ratios),len(x),len(cx),expected_dof,tuple(groups))
    return _finish(x,y,cx,cy,tuple(groups),tuple(blocks),min(ratios),gap,max_cal_error,max_dof)


def acquire_local_pairs_witnessed(fit_x,fit_y,cal_x,cal_y,role_widths,*,max_cal_error=.35,min_sv_ratio=1e-8,
                                  min_witness_gap=1e-10,z_floor=5.,max_dof=None):
    """Infer weak pair geometry only with an independent paired-CAL witness.

    FIT selects one topology. Every valid pair candidate is also scored on
    independent CAL using its *FIT-frozen* coefficients. CAL best topology
    must match FIT. The strongest CAL competitor's per-row loss minus the
    selected topology loss must have a positive conservative margin
    (mean minus z_floor*SE). This is an evidence heuristic, not a formal
    familywise confidence guarantee. No CAL-driven refit or HELD peek.
    """
    x,y,cx,cy=_qual_inputs(fit_x,fit_y,cal_x,cal_y,min_sv_ratio,max_cal_error)
    roles=role_groups(role_widths)
    if sum(map(len,roles))!=x.shape[1]or any(len(r)%2 or len(r)>16 for r in roles):
        raise ValueError("even role widths <=16 partition required")
    if not np.isfinite([min_witness_gap,z_floor]).all()or min(min_witness_gap,z_floor)<0:
        raise ValueError("nonnegative witness configuration required")
    expected_dof=2*x.shape[1]
    if max_dof is not None and expected_dof>max_dof:
        return UnitaryAcquisition(None,"budget_refused",None,None,None,None,len(x),len(cx),expected_dof,None)
    blocks=[]; groups=[]; ratios=[]; margins=[]
    for ids in roles:
        n=len(ids); fitcost=np.full((n,n),np.inf); calcost=fitcost.copy(); pair={}; rowloss={}
        fd=max(float(np.linalg.norm(y[:,ids])**2),1e-300)
        cd=max(float(np.linalg.norm(cy[:,ids])**2)/len(cx),1e-300)
        for i in range(n):
            for j in range(i+1,n):
                blockids=(ids[i],ids[j]); xx=x[:,blockids]; yy=y[:,blockids]
                try:b,r=_procrustes(xx,yy,min_sv_ratio)
                except ValueError:continue
                fitcost[i,j]=float(np.linalg.norm(xx@b-yy)**2)/fd
                losses=np.sum(abs(cx[:,blockids]@b-cy[:,blockids])**2,axis=1)/cd
                rowloss[(i,j)]=losses
                calcost[i,j]=float(losses.mean())
                pair[i,j]=b,r
        fs=_best_two_matching(fitcost); cs=_best_two_matching(calcost)
        if not fs or not cs:
            return UnitaryAcquisition(None,"rank_refused",None,None,None,None,len(x),len(cx),expected_dof,None)
        topology=fs[0][1]
        if cs[0][1]!=topology:
            return UnitaryAcquisition(None,"topology_disagrees",None,None,None,None,len(x),len(cx),expected_dof,None)
        if len(cs)>1:
            delta=sum(rowloss[e] for e in cs[1][1])-sum(rowloss[e] for e in topology)
            lower=float(delta.mean()-z_floor*delta.std(ddof=1)/np.sqrt(len(delta)))
            margins.append(lower)
        else:
            margins.append(float("inf"))
        for i,j in topology:
            b,r=pair[i,j]; groups.append((ids[i],ids[j])); blocks.append(b); ratios.append(r)
    margin=min(margins)
    if margin<min_witness_gap:
        return UnitaryAcquisition(None,"witness_refused",None,None,margin,min(ratios),len(x),len(cx),expected_dof,tuple(groups))
    return _finish(x,y,cx,cy,tuple(groups),tuple(blocks),min(ratios),margin if np.isfinite(margin)else None,max_cal_error,max_dof)
