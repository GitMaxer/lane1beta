"""FIT-only discovery of shared latent 2D unitary operator charts.

The learned basis is paid for in storage and compute. It does not expose
hidden true coordinates, true topology, or target answers at inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .local_unitary import LocalUnitary, fit_known_blocks, _procrustes
from .learn_phase import paired, row_keys, relative_error
from .phasors import pack_complex, unpack_real


def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _validate_bank(fit,cal):
    if set(fit)!=set(cal)or len(fit)<2 or any(not isinstance(k,str) or not k for k in fit):
        raise ValueError("at least two matched named observed operators required")
    keys=tuple(sorted(fit)); f={}; c={}; width=None
    for name in keys:
        x,y=paired(*fit[name]);cx,cy=paired(*cal[name])
        if width is None:width=x.shape[1]
        if x.shape[1]!=width or cx.shape[1]!=width or width%2:
            raise ValueError("same even complex width required")
        a,b=row_keys(x),row_keys(cx)
        if len(set(a))!=len(a)or len(set(b))!=len(b)or set(a)&set(b):
            raise ValueError("duplicate or reused source rows")
        f[name]=(x,y); c[name]=(cx,cy)
    # Across operators identical FIT rows allowed, but never a FIT source
    # appearing as CAL under another operator: stronger independence guard.
    allfit={k for x,_ in f.values() for k in row_keys(x)}
    allcal={k for x,_ in c.values() for k in row_keys(x)}
    if allfit&allcal:raise ValueError("cross-operator FIT/CAL source overlap")
    return keys,f,c,width


def _greedy_pair(energy):
    """Deterministic disjoint matching on nonnegative symmetric evidence.

    Greedy is an intentional bounded heuristic; CAL later qualifies it.
    Report reciprocal preference fraction separately. No latent oracle.
    """
    n=energy.shape[0]
    edges=[(-float(energy[i,j]),i,j)for i in range(n)for j in range(i+1,n)]
    edges.sort();used=set();groups=[]
    for _,i,j in edges:
        if i not in used and j not in used:
            groups.append((i,j));used.add(i);used.add(j)
    groups=tuple(sorted(groups))
    if len(used)!=n:raise RuntimeError("unmatched coordinate")
    partner=np.empty(n,dtype=int)
    for i,j in groups:partner[i]=j;partner[j]=i
    other=energy.copy();other[np.arange(n),np.arange(n)]=-np.inf
    reciprocal=float(np.mean(np.argmax(other,axis=1)==partner))
    return groups,reciprocal


def _block_mask(groups,n):
    mask=np.zeros((n,n),dtype=bool)
    for ids in groups:mask[np.ix_(ids,ids)]=True
    return mask


def _commutator(bank):
    vals=tuple(bank)
    n=vals[0].shape[0]
    return float(np.mean([np.linalg.norm(a@b-b@a)/np.sqrt(n)
                          for i,a in enumerate(vals)for b in vals[i+1:]]))


def _commutator_witness(fit_dense,cal_dense):
    """Independent coefficient-estimate direction agreement, not magnitude alone."""
    def vectorize(mats):
        return np.stack([a@b-b@a for i,a in enumerate(mats)for b in mats[i+1:]])
    a,b=vectorize(fit_dense),vectorize(cal_dense)
    dot=float(np.real(np.vdot(a,b)))
    energy=dot/(a.shape[0]*a.shape[-1])
    align=dot/max(float(np.linalg.norm(a)*np.linalg.norm(b)),1e-300)
    return energy,align


def _commutant_space(dense):
    """Solve for approximate common invariant operators via commutant energy.

    For row-major vec(P), U P U^H = kron(U,U*) vec(P). The PSD Hermitian
    sum L = Σ(2I - Ad_U - Ad_U^H) has low eigenspace of approximate
    commuting matrices. A true generic 2D block bank has n/2 projectors,
    modulo operators' common irreducible degeneracies. Training-only cost:
    O(n^4) dense workspace in this small reference (not a per-tick algorithm).
    """
    from scipy.linalg import eigh
    n=dense[0].shape[0]
    lap=np.zeros((n*n,n*n),dtype=np.complex128)
    for u in dense:
        ad=np.kron(u,u.conj())
        lap-=ad+ad.conj().T
    lap.flat[::n*n+1]+=2*len(dense)
    k=n//2
    vals,vec=eigh(lap,subset_by_index=(0,k),driver="evr",overwrite_a=True,check_finite=False)
    return vals,vec[:,:k]


def _commutant_candidates(dense,seed,attempts):
    vals,vec=_commutant_space(dense)
    n=dense[0].shape[0]
    rng=np.random.default_rng(seed+80001)
    out=[]
    for i in range(attempts):
        v=rng.normal(size=vec.shape[1])+1j*rng.normal(size=vec.shape[1])
        mat=(vec@v).reshape(n,n)
        mat=(mat+mat.conj().T)/2
        eig,basis=np.linalg.eigh(mat)
        out.append((i,eig,basis))
    return out,vals


def _basis_candidates(dense,seed,attempts):
    # A generic Hermitian member of the generated algebra shares the true
    # invariant blocks. Diagonalizing it exposes coordinates up to an
    # unknown within-block rotation and permutation, except degeneracies.
    parts=[]
    for w in dense:
        parts.append((w+w.conj().T)/2)
        parts.append((w-w.conj().T)/(2j))
    rng=np.random.default_rng(seed)
    for i in range(attempts):
        v=np.eye(len(parts))[i]if i<len(parts)else rng.normal(size=len(parts))
        v=v/np.linalg.norm(v)
        herm=sum(a*b for a,b in zip(v,parts))
        eig,basis=np.linalg.eigh(herm)
        yield i,eig,basis


def _chart_candidate(dense,basis):
    rot=tuple(basis.conj().T@w@basis for w in dense)
    n=basis.shape[0]
    energy=sum(abs(w)**2 for w in rot)
    energy=energy+energy.T
    np.fill_diagonal(energy,0.)
    groups,reciprocal=_greedy_pair(energy)
    mask=_block_mask(groups,n)
    # Relative Frobenius energy outside 2D blocks. Off-diagonal signal
    # retained inside blocks prevents vacuous pair alignment at identity.
    leak=float(sum(np.linalg.norm(w[~mask])**2 for w in rot)/(n*len(rot)))
    total_off=float(sum(np.linalg.norm(w[~np.eye(n,dtype=bool)])**2 for w in rot)/(n*len(rot)))
    within=max(0.,total_off-leak)
    return groups,leak,within,reciprocal


@dataclass(frozen=True)
class LatentChart:
    basis: np.ndarray
    names: tuple[str,...]
    local: tuple[LocalUnitary,...]

    def __post_init__(self):
        q=np.asarray(self.basis,dtype=np.complex128)
        n=q.shape[0]if q.ndim==2 else 0
        if n<2 or q.shape!=(n,n) or not np.isfinite(q).all() or not np.allclose(q.conj().T@q,np.eye(n),atol=2e-10,rtol=0):
            raise ValueError("finite square unitary basis required")
        names=tuple(self.names); ops=tuple(self.local)
        if len(names)!=len(ops)or not ops or len(set(names))!=len(names)or any(not isinstance(k,str)or not k for k in names):
            raise ValueError("unique named operators required")
        if any(not isinstance(op,LocalUnitary)or op.width!=n or op.groups!=ops[0].groups for op in ops):
            raise ValueError("shared local topology required")
        # Canonicalize learned groups adjacent in the chart. The choice is
        # only an internal coordinate reorder, not a learned-data change.
        # This removes per-operator gather/scatter for disjoint equal blocks.
        order=np.asarray([i for g in ops[0].groups for i in g])
        new_groups=[];offset=0
        for g in ops[0].groups:
            new_groups.append(tuple(range(offset,offset+len(g))));offset+=len(g)
        new_groups=tuple(new_groups)
        if tuple(ops[0].groups)!=new_groups:
            q=q[:,order]
            ops=tuple(LocalUnitary(new_groups,op.blocks)for op in ops)
        object.__setattr__(self,"basis",_freeze(q))
        object.__setattr__(self,"names",names);object.__setattr__(self,"local",ops)

    @property
    def width(self):return self.basis.shape[0]

    @property
    def parameter_nbytes(self):
        return self.basis.nbytes+sum(op.parameter_nbytes for op in self.local)

    @property
    def dense_reference_nbytes(self):
        return len(self.local)*self.width**2*np.dtype(np.complex128).itemsize

    @property
    def chart_dof(self):
        # Parameterization count (redundant gauge degrees possible).
        return self.width**2+sum(op.dof for op in self.local)

    def products(self,path):
        names=tuple(path)
        if not names:raise ValueError("nonempty path required")
        return 2*self.width**2+sum(self.local[self.names.index(name)].complex_products for name in names)

    def to_chart(self,x):
        x=np.asarray(x)
        if not x.ndim or x.shape[-1]!=self.width or not np.isfinite(x).all():
            raise ValueError("invalid input to chart")
        return x@self.basis

    def from_chart(self,x):
        x=np.asarray(x)
        if not x.ndim or x.shape[-1]!=self.width or not np.isfinite(x).all():
            raise ValueError("invalid chart vector")
        return x@self.basis.conj().T

    def apply_path(self,x,path,inverse=False):
        names=tuple(path)
        if not names:raise ValueError("nonempty path required")
        ops=tuple(self.local[self.names.index(name)]for name in names)
        z=self.to_chart(x)
        if inverse:
            for op in ops[::-1]:z=op.inverse().apply(z)
        else:
            for op in ops:z=op.apply(z)
        return self.from_chart(z)

    def fused_products(self,path,batch=1):
        """One cold local matrix fusion, then apply to batch rows."""
        names=tuple(path)
        if not names or batch<1:raise ValueError("nonempty path and positive batch required")
        self._pair_batch(names)  # validate all names/shape
        return (len(names)-1)*self.width*4+batch*(2*self.width**2+2*self.width)

    def _pair_batch(self,path):
        if any(len(g)!=2 for g in self.local[0].groups):
            raise ValueError("fused path currently requires equal 2D blocks")
        return [self.local[self.names.index(name)].batches[0][1]for name in path]

    def _fuse(self,path):
        names=tuple(path)
        if not names:raise ValueError("nonempty path required")
        mats=self._pair_batch(names)
        result=mats[0]
        for b in mats[1:]:result=result@b
        return result

    def _apply_fused(self,x,mats,inverse=False):
        z=self.to_chart(x)
        if inverse:mats=mats.conj().swapaxes(-1,-2)
        p=np.einsum("...gi,gij->...gj",z.reshape(*z.shape[:-1],self.width//2,2),mats,optimize=False)
        return self.from_chart(p.reshape(z.shape))

    def apply_path_fused(self,x,path,inverse=False):
        """Cold dynamically selected path: compose local blocks, not dense maps."""
        return self._apply_fused(x,self._fuse(path),inverse)

    def compile_path(self,path):
        names=tuple(path)
        return CompiledChartPath(self,names,self._fuse(names))

    def apply_real(self,x,path,inverse=False):
        return pack_complex(self.apply_path(unpack_real(x),path,inverse))

    def dense_equivalent(self,name):
        return self.basis@self.local[self.names.index(name)].as_dense()@self.basis.conj().T


@dataclass(frozen=True)
class CompiledChartPath:
    """Optional precomposed local path. Shared basis is not duplicated."""
    chart: LatentChart
    names: tuple[str,...]
    fused_blocks: np.ndarray

    def __post_init__(self):
        if not isinstance(self.chart,LatentChart):
            raise TypeError("expected LatentChart")
        x=np.asarray(self.fused_blocks,dtype=np.complex128)
        if x.shape!=(self.chart.width//2,2,2)or not np.isfinite(x).all():
            raise ValueError("invalid compiled blocks")
        if not np.allclose(x.conj().swapaxes(-1,-2)@x,np.eye(2),atol=2e-10,rtol=0):
            raise ValueError("compiled blocks not unitary")
        object.__setattr__(self,"names",tuple(self.names))
        object.__setattr__(self,"fused_blocks",_freeze(x))

    @property
    def additional_bytes(self):
        return self.fused_blocks.nbytes

    def apply(self,x,inverse=False):
        return self.chart._apply_fused(x,self.fused_blocks,inverse)


@dataclass(frozen=True)
class ChartAcquisition:
    model: LatentChart|None
    status: str
    fit_leak: float|None
    fit_pair_energy: float|None
    fit_reciprocal_fraction: float|None
    fit_commutator: float|None
    chosen_basis: int|None
    candidates: int
    eigengap: float|None
    cal_errors: dict
    cal_diagonal_errors: dict
    fitted_commutator: float|None
    dense_fit_min_ratio: float|None
    fit_seconds: float
    basis_method: str = "spectral"
    commutator_cross_energy: float|None = None
    commutator_alignment: float|None = None
    commutant_eigenvalues: tuple[float,...]|None = None


def acquire_latent_chart(fit,cal,*,seed=0,attempts=16,max_fit_leak=.15,min_pair_energy=.01,
                         min_commutator=.02,max_cal_error=.35,min_cal_gain=.01,min_sv_ratio=1e-8,
                         method="hybrid",min_commutator_alignment=.20,enforce_commutator_witness=True):
    """Discover one shared 2D chart using FIT only, then independent CAL gate.

    All basis candidates and topology selected by FIT offblock leakage. CAL
    compares against a same-basis diagonal model, not an external label.
    Commutes/unsupported/unrelated banks are refused instead of asserted.
    enforce_commutator_witness=False exists only for reproduction of the
    known-failing historical spectral diagnostic; not a qualified mode.
    """
    from time import perf_counter
    start=perf_counter()
    keys,f,c,n=_validate_bank(fit,cal)
    thresholds=[max_fit_leak,min_pair_energy,min_commutator,max_cal_error,min_cal_gain,min_sv_ratio,min_commutator_alignment]
    if method not in ("spectral","commutant","hybrid")or not isinstance(attempts,int)or attempts<1 or not np.isfinite(thresholds).all()or min(thresholds)<0:
        raise ValueError("invalid chart qualification configuration")
    dense=[];ratios=[]
    try:
        for name in keys:
            w,r=_procrustes(*f[name],min_sv_ratio)
            dense.append(w); ratios.append(r)
    except ValueError:
        return ChartAcquisition(None,"rank_refused",None,None,None,None,None,attempts,None,{}, {},None,None,perf_counter()-start)
    cr=_commutator(dense); cond=min(ratios)
    if cr<min_commutator:
        return ChartAcquisition(None,"commutative_refused",None,None,None,cr,None,attempts,None,{}, {},None,cond,perf_counter()-start)
    # Independent CAL observation bank yields a second dense operator fit.
    # This gate addresses artificial FIT commutators from noisy estimates.
    # Never use CAL matrices to choose the chart basis or topology.
    cross=None;align=None
    if enforce_commutator_witness:
        try:
            cal_dense=[_procrustes(*c[name],min_sv_ratio)[0]for name in keys]
        except ValueError:
            return ChartAcquisition(None,"cal_commutator_rank_refused",None,None,None,cr,None,attempts,None,{}, {},None,cond,perf_counter()-start,method)
        cross,align=_commutator_witness(dense,cal_dense)
        if cross<min_commutator**2 or align<min_commutator_alignment:
            return ChartAcquisition(None,"commutator_witness_refused",None,None,None,cr,None,attempts,None,{}, {},None,cond,perf_counter()-start,method,cross,align)
    candidates=[]; eigenvals=None
    def add_basis(method_name,options):
        for i,eig,q in options:
            groups,leak,within,reciprocal=_chart_candidate(dense,q)
            gap=float(np.min(np.diff(eig)))
            candidates.append((leak,-within,-reciprocal,method_name,i,gap,q,groups))
    if method in ("spectral","hybrid"):
        add_basis("spectral",_basis_candidates(dense,seed,attempts))
    if method in ("commutant","hybrid"):
        opts,vals=_commutant_candidates(dense,seed,attempts)
        eigenvals=tuple(float(v)for v in vals)
        add_basis("commutant",opts)
    # FIT-only selection, including basis-method selection.
    leak,negwithin,negrecip,selected,i,gap,q,groups=min(candidates,key=lambda x:x[:5]); within=-negwithin; reciprocal=-negrecip
    n_candidates=len(candidates)
    def receipt(status,errors=None,diag=None,comm=None,model=None):
        return ChartAcquisition(model,status,leak,within,reciprocal,cr,i,n_candidates,gap,errors or {},diag or {},comm,cond,perf_counter()-start,selected,cross,align,eigenvals)
    if leak>max_fit_leak or within<min_pair_energy:
        return receipt("fit_topology_refused")
    ops=[]; errors={}; diag={}
    for name in keys:
        x,y=f[name]; cx,cy=c[name]
        xx,yy=x@q,y@q; cxx,cyy=cx@q,cy@q
        r=fit_known_blocks(xx,yy,cxx,cyy,groups,min_sv_ratio=min_sv_ratio,max_cal_error=max_cal_error)
        if r.cal_error is not None:errors[name]=r.cal_error
        if r.operator is None:return receipt("calibration_refused",errors,diag)
        ops.append(r.operator)
        # Diagonal same-basis control learns phases only from identical FIT.
        d=fit_known_blocks(xx,yy,cxx,cyy,tuple((j,)for j in range(n)),
                           min_sv_ratio=min_sv_ratio,max_cal_error=1e6)
        if d.cal_error is None:return receipt("diagonal_support_refused",errors,diag)
        diag[name]=d.cal_error
    # At least one observed transition must benefit from block interactions;
    # some bank entries can be diagonal/identity inside a genuine shared chart.
    if max(diag[k]-errors[k]for k in keys)<min_cal_gain:
        return receipt("pair_gain_refused",errors,diag)
    fitted_comm=_commutator(tuple(op.as_dense()for op in ops))
    if fitted_comm<min_commutator:
        return receipt("fitted_commutative_refused",errors,diag,fitted_comm)
    model=LatentChart(q,keys,tuple(ops))
    return receipt("qualified",errors,diag,fitted_comm,model)
